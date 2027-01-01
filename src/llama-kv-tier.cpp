#include "llama-kv-tier.h"
#include "llama-ext.h"

#include "ggml-backend.h"
#include "ggml-defaults.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-moe-arena.h"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__linux__)
#    include <dirent.h>
#    include <fstream>
#elif defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <psapi.h>
#endif

namespace {

using kv_tier_vmm_avail_fn      = bool (*)(ggml_backend_dev_t);
using kv_tier_buft_fn           = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, const llama_kv_tier_spec *);
using kv_tier_get_stats_fn      = bool (*)(ggml_backend_buffer_t, llama_kv_tier_stats *);
using kv_tier_set_reserve_fn    = bool (*)(ggml_backend_buffer_t, size_t);
using kv_tier_ensure_meta_fn    = bool (*)(ggml_backend_buffer_t, uint32_t);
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

// "cutover complete"; with LLAMA_KV_TIER_LATE_CUTOVER also free VRAM against the reserve, which the move must not touch
static void kv_tier_log_cutover_complete(ggml_backend_dev_t dev, int64_t eff_reserve, bool late_cutover) {
    if (!late_cutover) {
        LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete: the oldest cells of the KV cache are in host "
                "memory now, replies get slower (a smaller --ctx-size keeps all on the GPU)\n", "evaluate");
        return;
    }
    size_t f_after = 0, t_after = 0;
    ggml_backend_dev_memory(dev, &f_after, &t_after);
    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 -> Stage 3 hybrid cutover complete (free %.0f MiB vs reserve %.0f MiB%s): the oldest cells of the "
            "KV cache are in host memory now, replies get slower (a smaller --ctx-size keeps all on the GPU)\n",
            "evaluate", double(f_after) / (1024.0 * 1024.0), double(eff_reserve) / (1024.0 * 1024.0),
            int64_t(f_after) >= eff_reserve ? "" : ", BELOW the reserve");
}

static bool is_inplace_tier_spec(const llama_kv_tier_spec & s) {
    return s.unit_cells == s.record_cells &&
           s.meta_head_bytes == 0 &&
           size_t(s.heads_local) * s.unit_head_bytes == s.record_stride;
}

// Memory the late cutover takes while Stage 1 still holds its pages: record metadata, which grows in steps and is planned
// for the growth after the next one, metadata for every unit that can stay on the card, and the largest staging buffer the
// plan can choose. Pages for the hot part itself come from what Stage 1 holds and the plan's own budget.
static int64_t kv_tier_late_peak(kv_tier_estimate_bytes_fn est_fn, ggml_backend_buffer_t buf,
        const llama_kv_tier_spec & spec, uint32_t total_records, uint32_t mapped_groups, uint32_t need, int64_t min_cells) {
    const int64_t unit_cells = std::max<int64_t>(1, spec.unit_cells);
    const int64_t total_u    = int64_t(total_records) * std::max<int64_t>(1, int64_t(spec.record_cells) / unit_cells);
    const int64_t read_u     = std::min(total_u, (min_cells + unit_cells - 1) / unit_cells);
    const int64_t stage_u    = std::min({ (read_u + 3) / 4, total_u - read_u, llama_kv_tier_step_in{}.stage_max_units });
    const uint32_t ahead     = llama_kv_tier_late_ahead(need, mapped_groups, total_records);
    llama_kv_tier_budget_est est{};
    if (!est_fn || !est_fn(buf, 1u, uint32_t(std::max<int64_t>(0, stage_u)), ahead, &est)) {
        return 0;
    }
    return int64_t(est.cutover_peak_extra_bytes) + int64_t(est.per_slot_meta_bytes) * total_u;
}

static void * kv_tier_proc(ggml_backend_dev_t dev, const char * name) {
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static int64_t env_i64(const char * name, int64_t def, int64_t min_val, int64_t max_val, bool * parsed_ok = nullptr) {
    if (parsed_ok) {
        *parsed_ok = false;
    }
    const char * s = std::getenv(name);
    if (!s || !s[0]) {
        return def;
    }
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s || errno == ERANGE) {
        return def;
    }
    while (*end && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0') {
        return def;
    }
    if (parsed_ok) {
        *parsed_ok = true;
    }
    return std::min<int64_t>(max_val, std::max<int64_t>(min_val, int64_t(v)));
}

static bool detect_linux_headless() {
#if defined(__linux__)
    const char * disp = std::getenv("DISPLAY");
    const char * way  = std::getenv("WAYLAND_DISPLAY");
    if ((disp && disp[0]) || (way && way[0])) {
        return false;
    }
    DIR * dir = opendir("/sys/class/drm");
    if (!dir) {
        return false;
    }
    bool connector_seen   = false;
    bool all_disconnected = true;
    while (struct dirent * ent = readdir(dir)) {
        const char * name = ent->d_name;
        if (!name || std::strncmp(name, "card", 4) != 0 || std::strchr(name, '-') == nullptr) {
            continue;
        }
        std::string status_path = std::string("/sys/class/drm/") + name + "/status";
        std::ifstream f(status_path);
        std::string status;
        if (!f.is_open() || !(f >> status) || status != "disconnected") {
            all_disconnected = false;
            break;
        }
        connector_seen = true;
    }
    closedir(dir);
    return connector_seen && all_disconnected;
#else
    return false;
#endif
}

} // anonymous namespace

static std::atomic<int> g_kv_tier_test_force_override{-1};

static std::atomic<size_t> g_kv_tier_compute{0};

void llama_kv_tier_set_compute(size_t bytes) {
    g_kv_tier_compute.store(bytes, std::memory_order_release);
}

size_t llama_kv_tier_compute() {
    return g_kv_tier_compute.load(std::memory_order_acquire);
}

static std::atomic<bool> g_kv_tier_fit_short{false};

void llama_kv_tier_set_fit_short(bool on) {
    g_kv_tier_fit_short.store(on, std::memory_order_release);
}

bool llama_kv_tier_fit_short() {
    return g_kv_tier_fit_short.load(std::memory_order_acquire);
}

static std::mutex g_kv_tier_keep_free_mutex;
static std::vector<std::pair<ggml_backend_dev_t, int64_t>> g_kv_tier_keep_free;

void llama_kv_tier_set_keep_free(ggml_backend_dev_t dev, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_kv_tier_keep_free_mutex);
    if (dev == nullptr) {
        g_kv_tier_keep_free.clear();
        return;
    }
    for (auto & [d, b] : g_kv_tier_keep_free) {
        if (d == dev) {
            b = int64_t(bytes);
            return;
        }
    }
    g_kv_tier_keep_free.emplace_back(dev, int64_t(bytes));
}

// a device that is not in the list (several cards behind one) takes the largest value
static int64_t kv_tier_keep_free(ggml_backend_dev_t dev) {
    std::lock_guard<std::mutex> lock(g_kv_tier_keep_free_mutex);
    int64_t most = 0;
    for (const auto & [d, b] : g_kv_tier_keep_free) {
        if (d == dev) {
            return b;
        }
        most = std::max(most, b);
    }
    return most;
}

static std::atomic<int64_t> g_kv_tier_host_need{0}, g_kv_tier_host_have{0};

void llama_kv_tier_set_host_short(int64_t need, int64_t have) {
    g_kv_tier_host_need.store(need, std::memory_order_release);
    g_kv_tier_host_have.store(have, std::memory_order_release);
}

void llama_kv_tier_get_host_short(int64_t * need, int64_t * have) {
    *need = g_kv_tier_host_need.load(std::memory_order_acquire);
    *have = g_kv_tier_host_have.load(std::memory_order_acquire);
}

bool llama_fit_count_growth() {
    const char * v = std::getenv("LLAMA_FIT_COUNT_GROWTH");
    return v != nullptr && std::atoi(v) != 0;
}

static bool kv_tier_margin_env() {
    static const bool on = [] { const char * v = std::getenv("LLAMA_FIT_CACHE_MARGIN"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

static std::atomic<int> g_kv_tier_test_margin{-1};

void llama_kv_tier_set_test_margin(int on) {
    g_kv_tier_test_margin.store(on, std::memory_order_release);
}

static bool kv_tier_margin_on() {
    const int test = g_kv_tier_test_margin.load(std::memory_order_acquire);
    return test >= 0 ? test != 0 : kv_tier_margin_env();
}

static bool kv_tier_reserve_by_hand() {
    static const bool own = [] { const char * e = std::getenv("LLAMA_KV_TIER_RESERVE_MIB"); return e != nullptr && *e; }();
    return own;
}

static int64_t kv_tier_keep_extra(ggml_backend_dev_t dev, int64_t total_vram) {
    const auto & cfg = llama_kv_tier_cfg();
    return kv_tier_reserve_by_hand() ? 0 : llama_kv_tier_keep_extra(kv_tier_keep_free(dev), cfg.reserve_mib << 20, total_vram, cfg.headless);
}

// LLAMA_FIT_CACHE_MARGIN: what the driver takes late stays free beside the margin, until a prompt needs that margin (kv_tier_drop_margin)
static int64_t kv_tier_late_bytes(bool margin_off) {
    return margin_off || !kv_tier_margin_on() || kv_tier_reserve_by_hand() ? 0 : int64_t(LLAMA_LATE_DRIVER_BYTES);
}

void llama_kv_tier_dev_memory(ggml_backend_device * dev, size_t * free, size_t * total, bool margin_off) {
    ggml_backend_dev_memory(dev, free, total);
    *free -= std::min(*free, size_t(kv_tier_keep_extra(dev, int64_t(*total)) + kv_tier_late_bytes(margin_off)));
}

void llama_kv_tier_set_test_force_override(int mode) {
    g_kv_tier_test_force_override.store(mode, std::memory_order_release);
}

bool llama_kv_tier_effective_force_on() {
    const int ov = g_kv_tier_test_force_override.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : llama_kv_tier_cfg().force_on;
}

const llama_kv_tier_config & llama_kv_tier_cfg() {
    static const llama_kv_tier_config cfg = []() {
        llama_kv_tier_config c;
        llama_kv_tier_resolve_enabled(
                std::getenv("LLAMA_KV_TIER"),
                llama_kv_tier_default_enabled(),
                c.enabled,
                c.explicit_on,
                c.force_on);
        // Compose cleanly with feat/v09-lsa-adapt-floor: honor LLAMA_KV_TIER_FLOOR_CELLS first,
        // falling back to LLAMA_LSA_KEEP_MIN_CELLS if set, else default 51,072 cells.
        // M5: Clamp env integers to bounded ranges so downstream MiB/cell arithmetic cannot overflow.
        constexpr int64_t kMaxCells = 1ll << 28; // 256M cells
        constexpr int64_t kMaxMib   = 1ll << 20; // 1 TiB in MiB
        const char * f_tier = std::getenv("LLAMA_KV_TIER_FLOOR_CELLS");
        const char * f_lsa  = std::getenv("LLAMA_LSA_KEEP_MIN_CELLS");
        bool ok_tier = false, ok_lsa = false;
        if (f_tier && f_tier[0]) {
            c.floor_cells    = env_i64("LLAMA_KV_TIER_FLOOR_CELLS", 51072, 0, kMaxCells, &ok_tier);
            c.floor_explicit = ok_tier;
        }
        if (!c.floor_explicit && f_lsa && f_lsa[0]) {
            c.floor_cells    = env_i64("LLAMA_LSA_KEEP_MIN_CELLS", 51072, 0, kMaxCells, &ok_lsa);
            c.floor_explicit = ok_lsa;
        }
        if (!c.floor_explicit) {
            c.floor_cells = 51072;
        }
        c.hysteresis_mib = env_i64("LLAMA_KV_TIER_HYSTERESIS_MIB", 256,  0,    kMaxMib);
        // R8-M2: Clamp non-urgent Stage 2 quantum to [1, 256] MiB so env overrides cannot violate the 256 MiB cap.
        c.quantum_mib    = env_i64("LLAMA_KV_TIER_QUANTUM_MIB",    32,   1,    256);
        // H4 + GH #233: Total-RAM-aware default host RAM floor (5 GiB on >= 48 GiB hosts,
        // scaled down to 2 GiB on 32 GiB / 1.5 GiB on 16-24 GiB so Qwen4 cold tier composes with PINHOST).
        // Hard 1 GiB (1,024 MiB) minimum env clamp preserves host OOM safety.
        const int64_t def_host_floor_mib = llama_kv_tier_default_host_floor_mib(llama_kv_tier_host_mem_total());
        c.host_floor_mib = env_i64("LLAMA_KV_TIER_HOST_FLOOR_MIB", def_host_floor_mib, 1024, kMaxMib, &c.host_floor_env);
        const char * hl  = std::getenv("LLAMA_KV_TIER_HEADLESS");
        c.headless       = llama_kv_tier_resolve_headless(hl, detect_linux_headless());
        const int64_t def_reserve_mib = c.headless ? 500 : 1024;
        c.reserve_mib    = env_i64("LLAMA_KV_TIER_RESERVE_MIB", def_reserve_mib, 256, kMaxMib);
        // LLAMA_KV_TIER_LATE_CUTOVER (default 1; 0 with LLAMA_DEFAULTS=legacy): leave Stage 1 only when its next growth
        // step and the memory of the move no longer fit above the reserve. 2: also for caches with LSA or QSA layers or a
        // hot ceiling.
        c.late_cutover   = uint8_t(env_i64("LLAMA_KV_TIER_LATE_CUTOVER", ggml_defaults_legacy() ? 0 : 1, 0, 2));
        // legacy turns the emergency move off also when LLAMA_KV_TIER_LATE_CUTOVER=1 is set by hand
        c.emergency_cutover = env_i64("LLAMA_KV_TIER_EMERGENCY_CUTOVER", ggml_defaults_legacy() ? 0 : 1, 0, 1) != 0;
        c.probation_slots = uint32_t(env_i64("LLAMA_KV_TIER_PROBATION_SLOTS", c.probation_slots, 0, 4096));
        c.admit_win       = llama_kv_tier_parse_admit_win(std::getenv("LLAMA_KV_TIER_ADMIT_WIN"));
        return c;
    }();
    return cfg;
}

size_t llama_kv_tier_spill_line(int64_t total_vram_bytes, ggml_backend_dev_t dev) {
    const auto & cfg = llama_kv_tier_cfg();
    const int64_t reserve = std::max(cfg.reserve_mib << 20, llama_kv_tier_hard_reserve(total_vram_bytes, cfg.headless));
    return size_t(reserve + (dev != nullptr ? kv_tier_keep_extra(dev, total_vram_bytes) : 0) + (std::max<int64_t>(0, cfg.hysteresis_mib) << 20));
}

// TEST-ONLY (off unless set): LLAMA_TEST_HOST_TOTAL_MIB replaces the reported total RAM and LLAMA_TEST_HOST_AVAIL_MIB
// CAPS the reported MemAvailable (never raises it), so a small-RAM host can be reproduced on a big one (GH #237).
static int64_t kv_tier_test_env_bytes(const char * name) {
    const int64_t mib = env_i64(name, -1, 0, 1ll << 20);
    return mib >= 0 ? (mib << 20) : -1;
}

static int64_t llama_kv_tier_host_mem_total_real();
static int64_t llama_kv_tier_host_mem_available_real();

int64_t llama_kv_tier_host_mem_total() {
    const int64_t t = kv_tier_test_env_bytes("LLAMA_TEST_HOST_TOTAL_MIB");
    return t >= 0 ? t : llama_kv_tier_host_mem_total_real();
}

int64_t llama_kv_tier_host_mem_available() {
    const int64_t real = llama_kv_tier_host_mem_available_real();
    const int64_t cap  = kv_tier_test_env_bytes("LLAMA_TEST_HOST_AVAIL_MIB");
    return (cap >= 0 && real >= 0) ? std::min(real, cap) : real;
}

// Linux: the shared reader of usable RAM. In a container or a systemd unit with a memory limit /proc/meminfo shows the
// whole host, and a cold tier sized by it gets the server killed at the limit. Without a limit it is /proc/meminfo.
static int64_t llama_kv_tier_host_mem_total_real() {
#if defined(__linux__)
    const size_t total = llama_moe_arena::total_memory();
    if (total > 0) {
        return int64_t(total);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return ms.ullTotalPhys > uint64_t(INT64_MAX) ? INT64_MAX : int64_t(ms.ullTotalPhys);
    }
#endif
    return -1;
}

static int64_t llama_kv_tier_host_mem_available_real() {
#if defined(__linux__)
    const size_t avail = llama_moe_arena::available_memory(); // 0 = unknown, 1 = a limit is reached
    if (avail > 0) {
        return int64_t(avail);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        uint64_t proc_ws = 0;
        uint64_t proc_priv = 0;
        using k32_get_pmc_fn = BOOL (WINAPI *)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
        static const k32_get_pmc_fn get_pmc = []() -> k32_get_pmc_fn {
            HMODULE k32 = GetModuleHandleA("kernel32.dll");
            return k32 ? reinterpret_cast<k32_get_pmc_fn>(
                    reinterpret_cast<void *>(GetProcAddress(k32, "K32GetProcessMemoryInfo"))) : nullptr;
        }();
        if (get_pmc) {
            PROCESS_MEMORY_COUNTERS_EX pmc{};
            pmc.cb = sizeof(pmc);
            if (get_pmc(GetCurrentProcess(), reinterpret_cast<PPROCESS_MEMORY_COUNTERS>(&pmc), sizeof(pmc))) {
                proc_ws   = uint64_t(pmc.WorkingSetSize);
                proc_priv = uint64_t(pmc.PrivateUsage);
            }
        }
        return llama_kv_tier_win_avail_bytes(
                uint64_t(ms.ullTotalPhys),
                uint64_t(ms.ullAvailPhys),
                uint64_t(ms.ullAvailPageFile),
                proc_ws,
                proc_priv,
                uint64_t(llama_mlock::total_locked_bytes()));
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
    const int64_t eff_floor = std::max<int64_t>(1ll << 30, floor_bytes);
    if (avail - g_host_pinned_inflight - bytes < eff_floor) {
        return false;
    }
    g_host_pinned_inflight += bytes;
    return true;
}

int64_t llama_kv_resident_host_floor_now() {
    const auto & tc = llama_kv_tier_cfg();
    return llama_kv_resident_host_floor_bytes(llama_kv_tier_host_mem_total(), tc.host_floor_env ? tc.host_floor_mib : -1);
}

bool llama_kv_resident_host_admit(int64_t bytes, llama_kv_resident_host_guard & g,
        int64_t host_avail_override, int64_t floor_override) {
    if (bytes <= 0) {
        return true;
    }
    const int64_t floor_b = std::max<int64_t>(1ll << 30, floor_override >= 0 ? floor_override : llama_kv_resident_host_floor_now());
    // measure, unknown-RAM handling, floor compare and reservation all under ONE mutex: a context that finished and
    // released between another context's measurement and its reservation can no longer be double-counted
    std::lock_guard<std::mutex> lock(g_host_admit_mutex);
    const int64_t avail = (host_avail_override == INT64_MIN) ? llama_kv_tier_host_mem_available() : host_avail_override;
    // unknown host RAM: the resident paths never refused on it (fail open), but the bytes are still recorded
    if (avail >= 0 && avail - g_host_pinned_inflight - bytes < floor_b) {
        return false;
    }
    g_host_pinned_inflight += bytes;
    g.reserved += bytes;
    return true;
}

void llama_kv_resident_host_release(int64_t bytes, llama_kv_resident_host_guard & g) {
    bytes = std::min(bytes, g.reserved);
    if (bytes <= 0) {
        return;
    }
    g.reserved -= bytes;
    llama_kv_tier_release_host_ram(bytes);
}

void llama_kv_tier_release_host_ram(int64_t bytes) {
    if (bytes <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_host_admit_mutex);
    g_host_pinned_inflight = std::max<int64_t>(0, g_host_pinned_inflight - bytes);
}

int64_t llama_kv_tier_host_pinned_inflight() {
    std::lock_guard<std::mutex> lock(g_host_admit_mutex);
    return g_host_pinned_inflight;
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

// the reserve this cache keeps at least (llama_kv_tier_margin_floor), 0 = LLAMA_FIT_CACHE_MARGIN is off
static int64_t kv_tier_entry_keep(const llama_kv_tier_runtime::entry & e, const llama_kv_tier_config & cfg, int64_t kv_cap_cells) {
    if (!kv_tier_margin_on() || e.margin_off) {
        return 0;
    }
    const int64_t rec    = std::max<int64_t>(1, int64_t(e.spec.record_cells));
    const int64_t cap    = kv_cap_cells > 0 ? kv_cap_cells : int64_t(e.total_records) * rec;
    const int64_t floor  = e.floor_cells > 0 ? e.floor_cells : cfg.floor_cells;
    const int64_t cells  = llama_kv_tier_sat_min_cells(floor, 0, std::max<int64_t>(0, e.window_cells), cap);
    const int64_t bytes  = (cells + rec - 1) / rec * int64_t(e.spec.record_stride) * int64_t(e.n_layers);
    return llama_kv_tier_margin_floor(cfg.reserve_mib << 20, e.baseline_free, bytes, 128ll << 20);
}

static int64_t kv_tier_sync_entry_reserve(
        llama_kv_tier_runtime::entry & e,
        const llama_kv_tier_config & cfg,
        int64_t total_vram,
        int64_t kv_cap_cells,
        bool sync_backend,
        int64_t * eff_span_out = nullptr) {
    int64_t eff_res = 0, eff_span = 0;
    llama_kv_tier_vram_band(cfg.reserve_mib << 20, 1024ll << 20, e.baseline_free,
            total_vram, cfg.headless, &eff_res, &eff_span);
    const bool full_gpu_e = e.explicit_full_gpu_kv ||
            (e.has_hot_ceiling && e.hot_ceiling_explicit && kv_cap_cells > 0 && e.hot_ceiling_cells >= kv_cap_cells);
    int64_t eff_hyst = std::max<int64_t>(0, cfg.hysteresis_mib) << 20;
    llama_kv_tier_calibrate_triggers(eff_res, eff_hyst, e.baseline_free, full_gpu_e, &eff_res, &eff_hyst, kv_tier_entry_keep(e, cfg, kv_cap_cells));
    if (sync_backend && eff_res > 0) {
        e.synced_hard_reserve = eff_res;
        auto res_fn = reinterpret_cast<kv_tier_set_reserve_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_set_hard_reserve"));
        if (res_fn) {
            res_fn(e.buf, size_t(eff_res + kv_tier_keep_extra(e.dev, total_vram) + kv_tier_late_bytes(e.margin_off))); // the backend sees the whole card
        }
    }
    if (eff_span_out) {
        *eff_span_out = eff_span;
    }
    return eff_res;
}

// The next step of the cache does not fit beside the margin: give the margin up for this chat before the prompt fails or the
// number of cells on the card goes down. The bytes for the driver go with it: free memory read before is larger by kv_tier_late_bytes(false)
// after this. True when more room comes of it; the backend gets the new reserve as well.
static bool kv_tier_drop_margin(
        llama_kv_tier_runtime::entry & e,
        const llama_kv_tier_config & cfg,
        int64_t total_vram,
        int64_t kv_cap_cells) {
    const int64_t late = kv_tier_late_bytes(e.margin_off);
    if (late == 0 && kv_tier_entry_keep(e, cfg, kv_cap_cells) == 0) {
        return false;
    }
    const int64_t had = kv_tier_sync_entry_reserve(e, cfg, total_vram, kv_cap_cells, /*sync_backend=*/false) + late;
    e.margin_off = true;
    e.baseline_free += e.baseline_free >= 0 ? late : 0; // as without the switch
    const int64_t now = kv_tier_sync_entry_reserve(e, cfg, total_vram, kv_cap_cells, /*sync_backend=*/true);
    if (now >= had) {
        return false;
    }
    LLAMA_LOG_WARN("%s: [KV-TIER] this prompt needs part of the free memory margin: %.0f instead of %.0f MiB stay free until the chat is cleared "
            "(a smaller --ctx-size or more free VRAM avoids it)\n", __func__, double(now) / (1024.0 * 1024.0), double(had) / (1024.0 * 1024.0));
    return true;
}

static void kv_tier_reconcile_post_load_baseline(
        llama_kv_tier_runtime::entry & e,
        const llama_kv_tier_config & cfg,
        int64_t dfree,
        int64_t total_vram,
        int64_t kv_cap_cells) {
    // Capture post-attach allocations (compute buffers + drafter) once while Stage 1 stays at boot_groups;
    // latch boot_groups = 0 once Stage 1 grows or leaves Stage 1 so VMM page growth never ratchets the reserve down.
    if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM || e.mapped_groups > e.boot_groups) {
        e.boot_groups = 0;
        return;
    }
    if (dfree > 0 && (e.baseline_free < 0 || dfree < e.baseline_free)) {
        e.baseline_free = dfree;
        kv_tier_sync_entry_reserve(e, cfg, total_vram, kv_cap_cells, /*sync_backend=*/true);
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

int64_t llama_kv_tier_runtime::min_active_resident_cells() const {
    int64_t min_cells = 0;
    for (const auto & e : entries) {
        if (e.stage != LLAMA_KV_TIER_STAGE3_HYBRID || !e.buf) {
            continue;
        }
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(e.stats_fn_cached);
        if (!stats_fn) {
            stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        }
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st) && st.active_slots > 0) {
            const int64_t cells = int64_t(st.active_slots) * int64_t(std::max<uint32_t>(1u, e.spec.unit_cells));
            min_cells = (min_cells == 0) ? cells : std::min(min_cells, cells);
        }
    }
    return min_cells;
}

bool llama_kv_tier_runtime::attach(
        ggml_backend_device * dev, ggml_backend_buffer * buf,
        const llama_kv_tier_spec & spec, uint32_t n_layers, uint32_t total_records,
        uint32_t initial_groups, int64_t hot_ceiling_cells, bool has_hot_ceiling,
        int64_t floor_cells, bool lsa_active, int64_t window_cells,
        llama_kv_tier_ceiling_kind ceiling_kind,
        bool explicit_full_gpu_kv) {
    if (!dev || !buf || n_layers == 0 || total_records == 0) {
        return false;
    }
    entry e;
    e.dev                  = dev;
    e.owning_be            = nullptr;
    e.buf                  = buf;
    e.spec                 = spec;
    e.n_layers             = n_layers;
    e.total_records        = total_records;
    e.mapped_groups        = total_records;
    e.stage                = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    e.hot_ceiling_cells    = hot_ceiling_cells;
    e.has_hot_ceiling      = has_hot_ceiling || (hot_ceiling_cells != 0);
    e.hot_ceiling_explicit = e.has_hot_ceiling && (ceiling_kind == llama_kv_tier_ceiling_kind::user_explicit);
    e.soft_ceiling_relaxed = false;
    e.explicit_full_gpu_kv = explicit_full_gpu_kv;
    e.floor_cells          = floor_cells;
    e.window_cells         = window_cells;
    e.lsa_active           = lsa_active;

    // B1 + H1 + M2-R2: Read actual boot-mapped groups from VMM first. If single-GPU first_ranges armed initial_groups,
    // mapped_groups already equals initial_groups; if Meta deferred 0-page boot ran (mapped_groups == 0) or
    // full alloc ran (mapped_groups > initial_groups), map/trim to exact target_init per card and fail loudly if
    // the required initial mapping could not be established!
    auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_get_stats"));
    e.stats_fn_cached = reinterpret_cast<void *>(stats_fn);
    e.vmm_available   = llama_kv_tier_dev_vmm_available(dev);
    llama_kv_tier_stats st{};
    if (stats_fn && stats_fn(buf, &st)) {
        e.mapped_groups = st.mapped_groups;
    }
    const uint32_t target_init = llama_kv_tier_boot_groups_capped(
            initial_groups, total_records, spec.record_cells, hot_ceiling_cells);
    if (target_init > 0 && e.mapped_groups != target_init) {
        auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(kv_tier_proc(dev, "ggml_backend_cuda_kv_tier_map_groups"));
        if (map_fn && map_fn(buf, target_init, nullptr)) {
            e.mapped_groups = target_init;
        } else if (stats_fn && stats_fn(buf, &st)) {
            e.mapped_groups = st.mapped_groups;
        }
        if (e.mapped_groups < target_init) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] failed to map initial Stage 1 boot pages (%u/%u groups) on %s\n",
                    __func__, e.mapped_groups, target_init, ggml_backend_dev_name(dev));
            return false;
        }
    }

    e.boot_groups = e.mapped_groups;
    e.init_groups = e.mapped_groups;

    size_t dfree = 0, dtotal = 0;
    llama_kv_tier_dev_memory(dev, &dfree, &dtotal);
    e.baseline_free = int64_t(dfree);
    e.total_vram    = int64_t(dtotal);

    // R3-H2: Propagate calibrated hard VRAM reserve floor into the CUDA backend buffer itself!
    {
        const auto & cfg = llama_kv_tier_cfg();
        const int64_t kv_cap_e = int64_t(e.total_records) * int64_t(std::max<uint32_t>(1u, e.spec.record_cells));
        kv_tier_sync_entry_reserve(e, cfg, e.total_vram, kv_cap_e, /*sync_backend=*/true);
    }

    LLAMA_LOG_INFO("%s: [KV-TIER] attached Stage 1 VMM buffer (%u layers, %u/%u initial groups mapped, "
            "unit=%u cells, heads=%u, strip_bytes=%zu, probation_slots<=%u, admit_win=%s, floor=%lld cells, 0 MiB pinned RAM, free=%.0f/%.0f MiB)\n",
            __func__, n_layers, e.mapped_groups, total_records, spec.unit_cells, spec.heads_local, llama_kv_tier_strip_bytes(spec),
            llama_kv_tier_cfg().probation_slots,
            llama_kv_tier_cfg().admit_win > 0 ? std::to_string(llama_kv_tier_cfg().admit_win).c_str() : "auto",
            (long long) (e.floor_cells > 0 ? e.floor_cells : llama_kv_tier_cfg().floor_cells),
            double(dfree) / (1024.0 * 1024.0), double(dtotal) / (1024.0 * 1024.0));
    entries.push_back(e);
    return true;
}

size_t llama_kv_tier_runtime::planned_deferred_host_bytes() const {
    size_t total = 0;
    for (const auto & e : entries) {
        if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && e.pinned_committed == 0) {
            const size_t planned = size_t(e.total_records) * e.spec.record_stride * size_t(e.n_layers);
            total = (planned > SIZE_MAX - total) ? SIZE_MAX : (total + planned);
        }
    }
    return total;
}

size_t llama_kv_tier_runtime::floor_reserve_extra_bytes(
        ggml_backend_device * dev, int64_t sinks_cells, int64_t tail_window_cells,
        int64_t moe_margin_bytes, int64_t lsa_window_cells, size_t * keep_part_out) const {
    if (keep_part_out) {
        *keep_part_out = 0;
    }
    if (!dev || entries.empty()) {
        return 0;
    }
    const auto & cfg = llama_kv_tier_cfg();
    auto sat_add_size = [](size_t a, size_t b) -> size_t {
        return a > SIZE_MAX - b ? SIZE_MAX : a + b;
    };
    size_t extra_total = 0;
    bool any_on_dev = false;
    int64_t late = 0;
    int64_t max_baseline_free = -1;
    int64_t max_total_vram = 0;
    for (const auto & e : entries) {
        if (e.dev != dev) {
            continue;
        }
        any_on_dev = true;
        late = std::max(late, kv_tier_late_bytes(e.margin_off));
        max_baseline_free = std::max(max_baseline_free, e.baseline_free);
        max_total_vram    = std::max(max_total_vram, e.total_vram);

        const uint32_t unit_cells   = std::max<uint32_t>(1u, e.spec.unit_cells);
        const uint32_t record_cells = std::max<uint32_t>(unit_cells, e.spec.record_cells);
        const uint32_t u_per_rec    = std::max<uint32_t>(1u, record_cells / unit_cells);
        const int64_t  total_units  = int64_t(e.total_records) * int64_t(u_per_rec);
        const int64_t  kv_cells     = int64_t(e.total_records) * int64_t(record_cells);
        // M5 + M4-R2 + M1-R12 + M1-R13: Overflow-safe per-entry (floor, window) pair!
        const int64_t  eff_floor    = e.floor_cells > 0 ? e.floor_cells : cfg.floor_cells;
        const int64_t  entry_win    = (e.window_cells >= 0)
                ? e.window_cells
                : llama_kv_tier_entry_window_cells(e.lsa_active, tail_window_cells, lsa_window_cells);
        const int64_t  min_cells    = llama_kv_tier_sat_min_cells(eff_floor, sinks_cells, entry_win, kv_cells);
        const uint32_t floor_u      = uint32_t(std::max<int64_t>(1, std::min(total_units, (min_cells + unit_cells - 1) / unit_cells)));

        size_t mapped_now = 0;
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            mapped_now = st.vmm_mapped;
        } else {
            mapped_now = size_t(e.mapped_groups) * e.spec.record_stride * e.n_layers;
        }

        const size_t slot_bytes_all = size_t(floor_u) * size_t(e.spec.heads_local) * size_t(e.spec.unit_head_bytes) * size_t(e.n_layers);
        size_t fixed_meta = 0, per_slot_meta = size_t(e.n_layers) * 24u, vmm_round = 0, peak_extra = 0;
        auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        if (est_fn && est_fn(e.buf, floor_u, 0u, e.mapped_groups, &est)) {
            fixed_meta    = est.fixed_meta_bytes;
            per_slot_meta = est.per_slot_meta_bytes;
            vmm_round     = est.vmm_hot_rounding_bytes;
            peak_extra    = est.cutover_peak_extra_bytes;
        } else {
            fixed_meta = size_t(e.n_layers) * (
                    size_t(e.total_records) * size_t(e.spec.heads_local) * size_t(e.spec.meta_head_bytes) +
                    size_t(e.total_records) * size_t(u_per_rec) * 16u);
            vmm_round  = size_t(e.n_layers) * (size_t(2) << 20);
        }
        const size_t steady_need = sat_add_size(sat_add_size(slot_bytes_all, size_t(floor_u) * per_slot_meta),
                sat_add_size(fixed_meta, vmm_round));
        const size_t peak_need   = sat_add_size(mapped_now, peak_extra);
        const size_t total_need  = std::max(steady_need, peak_need);
        if (total_need > mapped_now) {
            extra_total = sat_add_size(extra_total, total_need - mapped_now);
        }
    }
    if (any_on_dev) {
        // H2: Reserve the delta between the controller's calibrated hard VRAM reserve (e.g. 1,024 MiB headed
        // on 8/10/12 GB or total - 23,552 MiB on >= 24 GB) and the margin already covered by MoE auto-sizing,
        // plus cutover hysteresis so MoE expert cache never starves Stage 1 growth or Stage 2 cutover.
        size_t dfree = 0, dtotal = 0;
        llama_kv_tier_dev_memory(dev, &dfree, &dtotal);
        const int64_t total_v = dtotal > 0 ? int64_t(dtotal) : max_total_vram;
        const int64_t base_f  = max_baseline_free > 0 ? max_baseline_free : int64_t(dfree);
        int64_t eff_res = 0, eff_span = 0;
        llama_kv_tier_vram_band(cfg.reserve_mib << 20, 1024ll << 20, base_f, total_v, cfg.headless, &eff_res, &eff_span);
        const int64_t covered = std::max<int64_t>(0, moe_margin_bytes);
        if (eff_res > covered) {
            extra_total = sat_add_size(extra_total, size_t(eff_res - covered));
        }
        const bool hyst_added = extra_total > 0;
        if (hyst_added) {
            const size_t hyst_bytes = size_t(std::max<int64_t>(0, cfg.hysteresis_mib)) << 20;
            extra_total = sat_add_size(extra_total, hyst_bytes);
        }
        // the caller compares with the whole card: what the driver takes late, as far as that margin does not cover it already
        extra_total = sat_add_size(extra_total, size_t(std::max<int64_t>(0, late - std::max<int64_t>(0, covered - eff_res))));
        // (ONEKEEP) of the above, what is only held free: the band beyond the margin and the hysteresis
        // (the driver's late bytes are real use and stay in the reserve)
        if (keep_part_out) {
            const int64_t hyst = hyst_added ? std::max<int64_t>(0, cfg.hysteresis_mib) << 20 : 0;
            *keep_part_out = size_t(std::max<int64_t>(0, eff_res - covered) + hyst);
        }
    }
    return extra_total;
}

bool llama_kv_tier_runtime::ub_headroom_bytes(
        ggml_backend_device * dev, int64_t sinks_cells, int64_t tail_window_cells,
        int64_t lsa_window_cells, uint32_t n_sealed_records, uint32_t groups_needed,
        size_t * full_stage1_out, size_t * min_headroom_out, bool * stage1_active_out) const {
    if (full_stage1_out)   { *full_stage1_out   = 0; }
    if (min_headroom_out)  { *min_headroom_out  = 0; }
    if (stage1_active_out) { *stage1_active_out = false; }
    if (!dev || entries.empty()) {
        return false;
    }
    const auto & cfg = llama_kv_tier_cfg();

    size_t dfree = 0, dtotal = 0;
    llama_kv_tier_dev_memory(dev, &dfree, &dtotal);

    std::vector<llama_kv_tier_ub_dev_entry> dev_entries;
    int64_t late = 0;

    for (const auto & e : entries) {
        if (e.dev != dev) {
            continue;
        }
        late = std::max(late, kv_tier_late_bytes(e.margin_off));

        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats st{};
        const bool have_st = stats_fn && stats_fn(e.buf, &st);
        const uint32_t live_stage    = have_st ? st.stage : e.stage;
        const uint32_t live_mapped_g = have_st ? st.mapped_groups : e.mapped_groups;
        const int64_t  live_mapped_b = have_st
                ? int64_t(st.vmm_mapped)
                : int64_t(size_t(e.mapped_groups) * e.spec.record_stride * e.n_layers);

        const uint32_t unit_cells   = std::max<uint32_t>(1u, e.spec.unit_cells);
        const uint32_t record_cells = std::max<uint32_t>(unit_cells, e.spec.record_cells);
        const uint32_t u_per_rec    = std::max<uint32_t>(1u, record_cells / unit_cells);
        const int64_t  rec_bytes_total = int64_t(e.spec.record_stride) * int64_t(e.n_layers);
        const uint32_t clamped_need = std::min(std::max(groups_needed, live_mapped_g), e.total_records);

        int64_t next_growth_bytes  = 0;
        int64_t vmm_rounding_bytes = 0;
        int64_t cutover_peak_extra = 0;
        const bool s2_repacked = (live_stage == LLAMA_KV_TIER_STAGE2_CUTOVER) && !is_inplace_tier_spec(e.spec);
        if (live_stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM || s2_repacked) {
            const int64_t eff_floor = e.floor_cells > 0 ? e.floor_cells : cfg.floor_cells;
            const int64_t entry_win = (e.window_cells >= 0)
                    ? e.window_cells
                    : llama_kv_tier_entry_window_cells(e.lsa_active, tail_window_cells, lsa_window_cells);
            const int64_t cap_cells = int64_t(e.total_records) * int64_t(record_cells);
            const int64_t min_cells = llama_kv_tier_sat_min_cells(eff_floor, sinks_cells, entry_win, cap_cells);
            const uint32_t floor_u  = std::max<uint32_t>(1u, uint32_t(
                    (min_cells + int64_t(unit_cells) - 1) / int64_t(unit_cells)));
            const uint32_t init_est_slots = (have_st && st.active_slots > 0)
                    ? st.active_slots
                    : std::min(floor_u, e.total_records * u_per_rec);
            auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
            llama_kv_tier_budget_est est{};
            if (est_fn && est_fn(e.buf, init_est_slots, have_st ? st.stage_units : 0u, clamped_need, &est)) {
                next_growth_bytes  = int64_t(est.vmm_growth_delta_bytes);
                vmm_rounding_bytes = int64_t(est.vmm_hot_rounding_bytes);
                // late: a batch that needs no new cells needs no room for the move either
                cutover_peak_extra = !late_cutover_on(e) ? int64_t(est.cutover_peak_extra_bytes) :
                        next_growth_bytes <= 0 ? 0 : kv_tier_late_peak(
                                est_fn, e.buf, e.spec, e.total_records, live_mapped_g, clamped_need, min_cells);
            } else {
                next_growth_bytes = (clamped_need > live_mapped_g)
                        ? int64_t(clamped_need - live_mapped_g) * rec_bytes_total
                        : 0;
                vmm_rounding_bytes = int64_t(e.n_layers) * (2ll << 20);
            }
        }
        const uint32_t cur_sealed  = std::min(n_sealed_records, e.total_records);
        const uint32_t proj_sealed = std::min(std::max(cur_sealed, groups_needed), e.total_records);

        llama_kv_tier_ub_headroom_in in;
        in.stage                    = live_stage;
        in.headless                 = cfg.headless;
        in.in_place_codec           = is_inplace_tier_spec(e.spec);
        in.total_vram_bytes         = dtotal > 0 ? int64_t(dtotal) : e.total_vram;
        in.baseline_free_bytes      = e.baseline_free >= 0 ? e.baseline_free : int64_t(dfree);
        in.reserve_bytes            = cfg.reserve_mib << 20;
        in.pressure_span_bytes      = 1024ll << 20;
        in.hysteresis_bytes         = cfg.hysteresis_mib << 20;
        in.total_records            = int64_t(e.total_records);
        in.record_cells             = record_cells;
        in.record_bytes_total       = rec_bytes_total;
        in.n_layers                 = e.n_layers;
        in.vmm_page_bytes           = 2ll << 20;
        in.vmm_mapped_bytes         = live_mapped_b;
        in.vmm_page_rounding_bytes  = vmm_rounding_bytes;
        in.cutover_peak_extra_bytes = cutover_peak_extra;
        in.next_vmm_growth_bytes    = next_growth_bytes;
        in.quantum_bytes            = cfg.quantum_mib << 20;
        in.hot_ceiling_cells        = e.hot_ceiling_cells;
        in.has_hot_ceiling          = e.has_hot_ceiling;
        in.explicit_full_gpu_kv     = e.explicit_full_gpu_kv;
        in.keep_bytes               = kv_tier_entry_keep(e, cfg, 0);
        in.late_cutover             = late_cutover_on(e);

        const llama_kv_tier_ub_headroom_out out = llama_kv_tier_ub_headroom_batch(
                in, cur_sealed, proj_sealed, e.last_sealed_recs, clamped_need, e.s2_growth_rate);
        dev_entries.push_back({ live_stage, in.in_place_codec, next_growth_bytes, out });
    }

    if (dev_entries.empty()) {
        return false;
    }

    llama_kv_tier_ub_headroom_aggregate(
            dev_entries.data(), dev_entries.size(),
            std::max<int64_t>(0, cfg.hysteresis_mib) << 20,
            full_stage1_out, min_headroom_out, stage1_active_out);
    // the caller compares with the whole card
    llama_kv_tier_ub_headroom_add(size_t(kv_tier_keep_extra(dev, int64_t(dtotal)) + late), full_stage1_out, min_headroom_out);
    return true;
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
static bool llama_kv_tier_fast_path_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_KV_TIER_FAST_PATH");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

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
    clear_last_reject();
    if (entries.empty()) {
        return true;
    }
    const auto & cfg = llama_kv_tier_cfg();
    const bool fast_path = llama_kv_tier_fast_path_enabled();
    for (auto & e : entries) {
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto stats_fn = e.stats_fn_cached
                ? reinterpret_cast<kv_tier_get_stats_fn>(e.stats_fn_cached)
                : reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            e.stage         = st.stage;
            e.mapped_groups = st.mapped_groups;
        }
        if (st.parked) { // mapped_groups is the old Stage 1 count; no page is there to write
            set_last_reject(LLAMA_KV_TIER_REJECT_CUTOVER_FAILED);
            return false;
        }
        const uint32_t clamped = std::min(groups_needed, e.total_records);
        if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
            // Stage 3: host_dev backs all total_records; always writable!
            continue;
        }
        if (fast_path && clamped <= e.mapped_groups) {
            // Already mapped (or in-place Stage 2): skip cudaMemGetInfo / estimate_bytes on hot path!
            continue;
        }
        e.last_probe_us    = 0;
        e.last_headroom_ok = false;

        size_t dfree = 0, dtotal = 0;
        llama_kv_tier_dev_memory(e.dev, &dfree, &dtotal, e.margin_off);
        if (free_vram_override_ != INT64_MIN) {
            dfree = size_t(std::max<int64_t>(0, free_vram_override_ - kv_tier_late_bytes(e.margin_off)));
        }
        const int64_t total_vram_e = dtotal > 0 ? int64_t(dtotal) : e.total_vram;
        const int64_t kv_cap_e = int64_t(e.total_records) * int64_t(std::max<uint32_t>(1u, e.spec.record_cells));
        kv_tier_reconcile_post_load_baseline(e, cfg, int64_t(dfree), total_vram_e, kv_cap_e);
        const int64_t late = kv_tier_late_bytes(e.margin_off);
        const auto room = [&] { // once the margin is given up, the bytes for the driver are free as well
            return std::max<int64_t>(0, int64_t(dfree) + late - kv_tier_late_bytes(e.margin_off) - kv_tier_sync_entry_reserve(e, cfg, total_vram_e, kv_cap_e, /*sync_backend=*/false));
        };
        int64_t headroom = room();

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
        if (growth_bytes > headroom && kv_tier_drop_margin(e, cfg, total_vram_e, kv_cap_e)) {
            headroom = room();
        }

        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            if (is_inplace_tier_spec(e.spec)) {
                // In-place Stage 2: seals already write directly to host_dev (all total_records backed)!
                continue;
            }
            if (clamped <= e.mapped_groups) {
                continue;
            }
            // R2-H4 + M1-R4: Prefer extending Stage 2 VMM ONLY within BOTH explicit ceiling and VRAM headroom,
            // else fall back to urgent evacuation!
            const uint32_t rec_cells = std::max<uint32_t>(1u, e.spec.record_cells);
            if (llama_kv_tier_stage1_growth_allowed(int64_t(clamped), rec_cells,
                        e.hot_ceiling_cells, growth_bytes, headroom, e.hot_ceiling_explicit)) {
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
            set_last_reject(LLAMA_KV_TIER_REJECT_CUTOVER_FAILED);
            return false;
        }
        // R2-H1 + R5-H1 + M1-R4 + GH #233: Stage 1 growth MUST respect hard VRAM cap headroom always, and
        // explicit hot_ceiling_cells unless a soft/auto ceiling was relaxed by evaluate() on Stage 2 veto/failure!
        if (clamped > e.mapped_groups) {
            const uint32_t rec_cells = std::max<uint32_t>(1u, e.spec.record_cells);
            const bool enforce_ceil = e.has_hot_ceiling && (e.hot_ceiling_explicit || !e.soft_ceiling_relaxed);
            const bool breaches_ceil = enforce_ceil && (kv_tier_exceeds_explicit_ceiling(e, clamped) ||
                (e.hot_ceiling_cells > 0 && int64_t(clamped) > e.hot_ceiling_cells / int64_t(rec_cells)));
            if (breaches_ceil ||
                !llama_kv_tier_stage1_growth_allowed(int64_t(clamped), rec_cells,
                        e.hot_ceiling_cells, growth_bytes, headroom, enforce_ceil)) {
                if (breaches_ceil) {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM growth to %u groups (%lld cells) would breach %s hot ceiling (%lld cells)\n",
                            __func__, clamped, (long long) (int64_t(clamped) * int64_t(rec_cells)),
                            e.hot_ceiling_explicit ? "explicit" : "auto",
                            (long long) e.hot_ceiling_cells);
                    set_last_reject(LLAMA_KV_TIER_REJECT_HOT_CEILING);
                } else {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM growth to %u groups (+%.1f MiB) would breach VRAM cap (headroom %.1f MiB)\n",
                            __func__, clamped, double(growth_bytes) / (1024.0 * 1024.0), double(headroom) / (1024.0 * 1024.0));
                    set_last_reject(LLAMA_KV_TIER_REJECT_VRAM_CAP);
                }
                return false;
            }
            auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
            if (!map_fn || (!map_fn(e.buf, clamped, be) &&
                    !(kv_tier_drop_margin(e, cfg, total_vram_e, kv_cap_e) && map_fn(e.buf, clamped, be)))) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] Stage 1 VMM map to %u groups failed (OOM)\n", __func__, clamped);
                set_last_reject(LLAMA_KV_TIER_REJECT_VRAM_CAP);
                return false;
            }
            e.mapped_groups = clamped;
            if (e.mapped_groups > e.boot_groups) {
                e.boot_groups = 0;
            }
        }
    }
    return true;
}

static std::atomic<int32_t> g_kv_tier_pause_depth{0};

void llama_kv_tier_runtime::pause_push() {
    g_kv_tier_pause_depth.fetch_add(1, std::memory_order_acq_rel);
}

void llama_kv_tier_runtime::pause_pop() {
    int32_t prev = g_kv_tier_pause_depth.load(std::memory_order_acquire);
    while (prev > 0 && !g_kv_tier_pause_depth.compare_exchange_weak(
            prev, prev - 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    }
}

bool llama_kv_tier_runtime::is_paused() {
    return g_kv_tier_pause_depth.load(std::memory_order_acquire) > 0;
}

bool llama_kv_tier_runtime::evaluate(
        int64_t kv_size_cells, int64_t n_kv_cells, uint32_t n_sealed_records,
        uint32_t groups_needed, uint32_t n_active_streams,
        int64_t keep_cur_cells, int64_t sinks_cells, int64_t tail_window_cells,
        ggml_backend * fallback_be, int64_t lsa_window_cells) {
    clear_last_reject();
    if (entries.empty() || is_paused()) {
        return true;
    }
    const auto & cfg = llama_kv_tier_cfg();
    const bool fast_path = llama_kv_tier_fast_path_enabled();
    bool all_ok = true;
    // A move asked for by a compute buffer (set_emergency_move). Several cards: the caller does not say which one is
    // short, so a card with more than 1 GiB free above its reserve is left alone when another card has less.
    const bool forced_call = emergency_move_ && cfg.emergency_cutover;
    const auto plenty = [&](const entry & e) {
        size_t f = 0, t = 0;
        llama_kv_tier_dev_memory(e.dev, &f, &t, e.margin_off);
        if (free_vram_override_ != INT64_MIN) {
            f = size_t(std::max<int64_t>(0, free_vram_override_ - kv_tier_late_bytes(e.margin_off)));
        }
        return int64_t(f) > std::max<int64_t>(cfg.reserve_mib << 20,
                llama_kv_tier_hard_reserve(int64_t(t), cfg.headless)) + (1ll << 30);
    };
    const bool some_short = forced_call && std::any_of(entries.begin(), entries.end(),
            [&](const entry & e) { return !plenty(e); });

    for (auto & e : entries) {
        const bool forced = forced_call && !(some_short && plenty(e));
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto stats_fn = e.stats_fn_cached
                ? reinterpret_cast<kv_tier_get_stats_fn>(e.stats_fn_cached)
                : reinterpret_cast<kv_tier_get_stats_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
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

        const uint32_t clamped_need = std::min(std::max(groups_needed, e.mapped_groups), e.total_records);
        // Stage 2/3: the per-record metadata covers the record high-water only, so grow it before this batch writes
        // or reads records past it; if it cannot grow, this batch is refused (evaluate() returns false) and nothing
        // runs on records the metadata does not cover.
        if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
            auto meta_fn = reinterpret_cast<kv_tier_ensure_meta_fn>(kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_ensure_meta"));
            if (meta_fn && !meta_fn(e.buf, std::max(clamped_need, groups_needed))) {
                LLAMA_LOG_ERROR("%s: [KV-TIER] cannot grow the record metadata to %u records\n", __func__, clamped_need);
                set_last_reject(LLAMA_KV_TIER_REJECT_META_OOM);
                all_ok = false;
                continue;
            }
        }
        const int64_t  now_us       = fast_path ? ggml_time_us() : 0;
        if (fast_path && !emergency_move_ && host_avail_override_ == INT64_MIN && free_vram_override_ == INT64_MIN &&
                e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM &&
                clamped_need <= e.mapped_groups &&
                n_sealed_records == e.last_sealed_recs &&
                !e.lsa_active &&
                !kv_tier_exceeds_explicit_ceiling(e, clamped_need) &&
                e.last_headroom_ok &&
                e.last_probe_us > 0 && now_us >= e.last_probe_us && (now_us - e.last_probe_us) < 250000) {
            continue;
        }

        size_t dfree = 0, dtotal = 0;
        llama_kv_tier_dev_memory(e.dev, &dfree, &dtotal, e.margin_off);
        if (free_vram_override_ != INT64_MIN) {
            dfree = size_t(std::max<int64_t>(0, free_vram_override_ - kv_tier_late_bytes(e.margin_off)));
        }
        // Preserve post-load steady baseline_free: do NOT ratchet baseline_free upward forever when
        // CACHELOAN / ub_fit_rows temporarily frees MoE cache or compute buffers!
        if (e.baseline_free < 0) {
            e.baseline_free = int64_t(dfree);
        }
        if (dtotal > 0) {
            e.total_vram = int64_t(dtotal);
        }
        // Memory the draft model's prompt buffer takes after this call: the move to host memory and the size of the hot part
        // are planned without it, or the next prompt finds no room for that buffer.
        const int64_t dfree_all = int64_t(dfree);
        const int64_t draft_room = e.draft_room_off || !draft_room_fn ? 0 :
                std::max<int64_t>(0, std::min(draft_room_fn(e.dev, late_cutover_on(e)), dfree_all));
        const int64_t kv_cap_now = kv_size_cells > 0
                ? kv_size_cells
                : (int64_t(e.total_records) * int64_t(std::max<uint32_t>(1u, e.spec.record_cells)));
        kv_tier_reconcile_post_load_baseline(e, cfg, int64_t(dfree), e.total_vram, kv_cap_now);
        dfree -= size_t(draft_room);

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
        int64_t late_peak           = 0;
        int64_t exact_pinned_bytes  = 0;

        auto est_fn = reinterpret_cast<kv_tier_estimate_bytes_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_estimate_bytes"));
        llama_kv_tier_budget_est est{};
        // Initial probe using minimum floor slots so we don't overstate cutover peak before Pass 2 refines the exact plan.
        const int64_t entry_floor_cells = e.floor_cells > 0 ? e.floor_cells : cfg.floor_cells;
        const int64_t entry_window_cells = (e.window_cells >= 0)
                ? e.window_cells
                : llama_kv_tier_entry_window_cells(e.lsa_active, tail_window_cells, lsa_window_cells);
        const int64_t cap_cells_e = kv_size_cells > 0 ? kv_size_cells : (int64_t(e.total_records) * int64_t(e.spec.record_cells));
        const int64_t probe_min_cells = llama_kv_tier_sat_min_cells(entry_floor_cells, sinks_cells, entry_window_cells, cap_cells_e);
        const uint32_t floor_u = std::max<uint32_t>(1u, uint32_t(
                (probe_min_cells + int64_t(e.spec.unit_cells) - 1) /
                std::max<int64_t>(1, int64_t(e.spec.unit_cells))));
        const uint32_t init_est_slots = st.active_slots > 0 ? st.active_slots : std::min(floor_u, e.total_records * u_per_rec);
        if (est_fn && est_fn(e.buf, init_est_slots, st.stage_units, clamped_need, &est)) {
            next_growth_bytes   = int64_t(est.vmm_growth_delta_bytes);
            fixed_meta_total    = int64_t(est.fixed_meta_bytes);
            per_slot_meta_total = int64_t(est.per_slot_meta_bytes);
            vmm_rounding_bytes  = int64_t(est.vmm_hot_rounding_bytes);
            cutover_peak_extra  = int64_t(est.cutover_peak_extra_bytes);
            exact_pinned_bytes  = int64_t(est.pinned_host_total_bytes);
            if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && next_growth_bytes > 0 && late_cutover_on(e)) {
                late_peak = kv_tier_late_peak(est_fn, e.buf, e.spec, e.total_records, e.mapped_groups, clamped_need,
                        probe_min_cells);
            }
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
        const int64_t  cur_logical  = llama_kv_tier_stage1_logical_growth(
                n_sealed_records, e.last_sealed_recs, clamped_need, rec_bytes_total, next_growth_bytes);
        if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
            e.s2_growth_rate = std::max<int64_t>(cur_logical, (e.s2_growth_rate * 7) / 8);
        } else {
            e.s2_growth_rate = cur_logical;
        }
        e.last_sealed_recs = n_sealed_records;
        const int64_t prealloc_slack = (st.vmm_mapped > size_t(n_sealed_records) * size_t(rec_bytes_total))
                ? int64_t(st.vmm_mapped - size_t(n_sealed_records) * size_t(rec_bytes_total))
                : 0;
        int64_t eff_span_now = 0;
        const int64_t eff_res_now = kv_tier_sync_entry_reserve(
                e, cfg, e.total_vram, kv_cap_now, /*sync_backend=*/false, &eff_span_now);
        const int64_t cur_headroom = std::max<int64_t>(0, int64_t(dfree) - eff_res_now);

        llama_kv_tier_step_in in;
        in.stage                     = e.stage;
        in.vmm_available             = fast_path ? e.vmm_available : llama_kv_tier_dev_vmm_available(e.dev);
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
        in.next_needed_records       = int64_t(clamped_need);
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
        const int64_t entry_keep_cur = e.lsa_active ? keep_cur_cells : entry_floor_cells;
        in.in_place_codec            = inplace;
        in.late_cutover              = late_cutover_on(e);
        in.late_peak_bytes           = late_peak;
        in.sinks_cells               = sinks_cells;
        in.window_cells              = entry_window_cells;
        in.keep_floor_cells          = entry_floor_cells;
        in.keep_cur_cells            = entry_keep_cur;
        in.hot_ceiling_cells         = e.hot_ceiling_cells;
        in.has_hot_ceiling           = e.has_hot_ceiling;
        in.hot_ceiling_explicit      = e.hot_ceiling_explicit;
        in.explicit_full_gpu_kv      = e.explicit_full_gpu_kv;
        in.keep_bytes                = kv_tier_entry_keep(e, cfg, kv_cap_now);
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
        uint32_t probation_slots    = 0;
        {
            std::lock_guard<std::mutex> lock(g_host_admit_mutex);
            in.host_avail_bytes            = (host_avail_override_ == INT64_MIN)
                    ? llama_kv_tier_host_mem_available()
                    : host_avail_override_;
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
                    // R5-H2 + M3-R3: Validate transient cutover peak fits inside available headroom above hard reserve;
                    // if tight, trim staging first, search page-aligned hot targets down to effective_min, then run
                    // final shared peak + mirror-inclusive host-floor admission check!
                    if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER &&
                        est_fn(e.buf, dec.target_hot_units, dec.stage_units, clamped_need, &plan_est)) {
                        // After a refused cutover, where the prompt would fail otherwise, the one-time cutover peak may
                        // borrow part of the reserve (llama_kv_tier_cutover_peak_borrow); so does the final admission below.
                        const int64_t peak_borrow = !e.tight_cutover ? 0 :
                                llama_kv_tier_cutover_peak_borrow(dec.eff_reserve_bytes);
                        const int64_t raw_free_headroom = std::max<int64_t>(0, int64_t(dfree) - (dec.eff_reserve_bytes - peak_borrow));
                        if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom && dec.stage_units > 0) {
                            const bool compact_on = llama_kv_tier_compact_cutover_on(std::getenv("LLAMA_KV_TIER_COMPACT_CUTOVER"));
                            const uint32_t orig_stage = dec.stage_units;
                            const uint32_t kept_stage = !compact_on ? 0u : llama_kv_tier_compact_stage(orig_stage, [&](uint32_t units) {
                                return est_fn(e.buf, dec.target_hot_units, units, clamped_need, &plan_est) &&
                                       int64_t(plan_est.cutover_peak_extra_bytes) <= raw_free_headroom;
                            });
                            dec.stage_units = kept_stage;
                            if (kept_stage == 0u) {
                                dec.enable_admit_2hit = false; // GH #252: never enable 2-hit admission without staging buffer
                                est_fn(e.buf, dec.target_hot_units, 0u, clamped_need, &plan_est);
                            }
                            if (compact_on) {
                                dec.why += " [stage trimmed " + std::to_string(orig_stage) + " -> " + std::to_string(kept_stage) + "]";
                            }
                        }
                        if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom) {
                            const uint32_t u_per_rec = std::max<uint32_t>(1u, e.spec.record_cells / std::max<uint32_t>(1u, e.spec.unit_cells));
                            const int64_t total_u    = int64_t(e.total_records) * int64_t(u_per_rec);
                            const int64_t kv_c       = kv_size_cells > 0 ? kv_size_cells : (total_u * int64_t(e.spec.unit_cells));
                            const int64_t min_c      = llama_kv_tier_sat_min_cells(entry_floor_cells, sinks_cells, entry_window_cells, kv_c);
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
                                dec.target_hot_units  = best_cand;
                                dec.target_hot_cells  = int64_t(best_cand) * int64_t(e.spec.unit_cells);
                                dec.stage_units       = 0;
                                dec.floor_clamped     = (best_cand <= eff_min);
                                dec.enable_admit_2hit = false; // GH #252: never enable 2-hit admission without staging buffer
                                plan_est              = best_est;
                            }
                        }
                        llama_kv_tier_finalize_peak_admission(
                                dec, plan_est, int64_t(dfree),
                                in.host_avail_bytes, g_host_pinned_inflight, in.host_floor_bytes,
                                [&](llama_kv_tier_budget_est * est_out) {
                                    est_fn(e.buf, dec.target_hot_units, 0u, clamped_need, est_out);
                                },
                                peak_borrow);
                        if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && late_cutover_on(e) && !dec.floor_clamped) {
                            const int64_t u_cells = std::max<int64_t>(1, e.spec.unit_cells);
                            const int64_t kv_c    = kv_size_cells > 0 ? kv_size_cells : int64_t(e.total_records) * int64_t(e.spec.record_cells);
                            const int64_t min_c   = llama_kv_tier_sat_min_cells(entry_floor_cells, sinks_cells, entry_window_cells, kv_c);
                            dec.target_hot_units  = llama_kv_tier_late_trim(dec.target_hot_units, uint32_t((min_c + u_cells - 1) / u_cells),
                                    size_t(e.spec.heads_local) * size_t(e.spec.unit_head_bytes), e.n_layers);
                            dec.target_hot_cells  = int64_t(dec.target_hot_units) * u_cells;
                        }
                        // Probation only takes VRAM that is left over: in the steady state after the hot slots and the stage, and at the cutover peak without borrowing from the reserve.
                        if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && dec.stage_units > 0) {
                            const int64_t steady_spare = dec.slot_budget_bytes -
                                    int64_t(dec.target_hot_units) * (unit_slot_total + per_slot_meta_total) -
                                    int64_t(dec.stage_units) * in.stage_copies * stage_unit_bytes;
                            const int64_t peak_spare = int64_t(dfree) - dec.eff_reserve_bytes - int64_t(plan_est.cutover_peak_extra_bytes);
                            probation_slots = llama_kv_tier_probation_fit(cfg.probation_slots, std::min(steady_spare, peak_spare),
                                    e.n_layers, int64_t(plan_est.total_units_all_layers), stage_unit_bytes);
                        }
                    }
                }
            }
            if (forced && dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
                // the planned move keeps everything above the reserve on the card: take the floor path below instead
                dec.action = LLAMA_KV_TIER_ACT_NONE;
            }
            if (dec.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER && dec.planned_pinned_bytes > 0) {
                g_host_pinned_inflight += dec.planned_pinned_bytes;
                reserved_host_bytes = dec.planned_pinned_bytes;
            }
        }

        // R2-H1 + R5-H1 + M1-R3 + GH #233: Strict hard-cap headroom + explicit ceiling helper gating Stage 1 fallback.
        // When Stage 2 host-RAM spill is vetoed/unavailable and the ceiling came only from an auto/default soft cap
        // (hot_ceiling_explicit == false), relax the soft ceiling so Stage 1 grows within hard VRAM cap headroom!
        // Growth on the card may use the room kept for the draft model: a prompt that fits comes before drafts.
        int64_t headroom = std::max<int64_t>(0, dfree_all - dec.eff_reserve_bytes);
        // The margin goes first, before the draft model's room and before cells. With a ceiling set by the user the prompt also
        // fails when the growth itself would fit, because the cells may not pass that ceiling.
        const bool ceiling_ends_prompt = e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && e.has_hot_ceiling && e.hot_ceiling_explicit &&
                (clamped_need > e.mapped_groups || kv_tier_exceeds_explicit_ceiling(e, clamped_need));
        if (dec.budget_infeasible && (next_growth_bytes > headroom || ceiling_ends_prompt) &&
                kv_tier_drop_margin(e, cfg, e.total_vram, kv_cap_now)) {
            return evaluate(kv_size_cells, n_kv_cells, n_sealed_records, groups_needed, n_active_streams,
                    keep_cur_cells, sinks_cells, tail_window_cells, fallback_be, lsa_window_cells);
        }
        if (draft_room > 0 && dec.budget_infeasible && (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM || next_growth_bytes > headroom)) {
            LLAMA_LOG_WARN("%s: [KV-TIER] the card is too small to keep %.0f MiB for the prompt buffer of the draft model\n",
                    __func__, double(draft_room) / (1024.0 * 1024.0));
            e.draft_room_off = true;
            return evaluate(kv_size_cells, n_kv_cells, n_sealed_records, groups_needed, n_active_streams,
                    keep_cur_cells, sinks_cells, tail_window_cells, fallback_be, lsa_window_cells);
        }
        // The planned move does not fit any more (another program took the memory). Move now, sized from the memory free
        // now, and release Stage 1 pages first if the move's own allocations do not fit in what is free.
        bool release_first = false;
        bool emergency     = false;
        // A ceiling that cannot hold the floor never moves. An explicit ceiling also ends a growth that would fit the card.
        const bool ceiling_unfit = e.has_hot_ceiling && (e.hot_ceiling_cells <= 0 || !llama_kv_tier_ceiling_fits_floor(
                probe_min_cells, e.hot_ceiling_cells, e.spec.unit_cells, int64_t(e.total_records) * int64_t(u_per_rec)));
        // a growth inside an explicit ceiling that fits the card does not fail
        const bool growth_fails  = (clamped_need > e.mapped_groups && next_growth_bytes > headroom) ||
                (e.has_hot_ceiling && e.hot_ceiling_explicit && kv_tier_exceeds_explicit_ceiling(e, clamped_need));
        if (est_fn && emergency_allowed_ && !ceiling_unfit && dec.action == LLAMA_KV_TIER_ACT_NONE &&
                llama_kv_tier_emergency_retry_ok(e.emergency_fail_us, e.emergency_fail_free, ggml_time_us(), int64_t(dfree)) &&
                llama_kv_tier_emergency_should_cutover(
                    cfg.emergency_cutover, e.stage,
                    forced || (dec.budget_infeasible && growth_fails))) {
            std::lock_guard<std::mutex> lock(g_host_admit_mutex);
            in.host_avail_bytes            = (host_avail_override_ == INT64_MIN)
                    ? llama_kv_tier_host_mem_available()
                    : host_avail_override_;
            in.host_pinned_committed_bytes = g_host_pinned_inflight;
            llama_kv_tier_step_in em_in = in;
            em_in.cutover_peak_extra_bytes = 0;
            em_in.late_peak_bytes          = 0;
            llama_kv_tier_step_out em = llama_kv_tier_step(em_in);
            // a compute buffer needs the room: keep the floor only
            const bool     planned  = !forced && em.action == LLAMA_KV_TIER_ACT_BEGIN_CUTOVER;
            const size_t   layer_u  = size_t(e.spec.heads_local) * size_t(e.spec.unit_head_bytes);
            const uint32_t units    = llama_kv_tier_emergency_units(
                    planned ? em.target_hot_units : 0u, floor_u, int64_t(st.vmm_mapped), layer_u, e.n_layers);
            if (units > 0 && em.action != LLAMA_KV_TIER_ACT_HOST_RAM_VETO) {
                const uint32_t hot = llama_kv_tier_late_trim(units, floor_u, layer_u, e.n_layers);
                uint32_t stage_u   = planned ? em.stage_units : 0u;
                llama_kv_tier_budget_est em_est{};
                llama_kv_tier_emergency_mode mode = LLAMA_KV_TIER_EMERGENCY_REFUSED;
                for (int it = 0; it < 2 && mode == LLAMA_KV_TIER_EMERGENCY_REFUSED; ++it) {
                    if (it == 1) {
                        stage_u = 0;
                    }
                    // a forced move must give back more than it allocates
                    if (est_fn(e.buf, hot, stage_u, clamped_need, &em_est) && (!forced ||
                            llama_kv_tier_emergency_releasable(int64_t(st.vmm_mapped), hot, layer_u, e.n_layers) >
                                    int64_t(em_est.cutover_peak_extra_bytes) + (16ll << 20))) {
                        mode = llama_kv_tier_emergency_admit(
                                int64_t(em_est.cutover_peak_extra_bytes), int64_t(dfree),
                                llama_kv_tier_emergency_releasable(int64_t(st.vmm_mapped), hot, layer_u, e.n_layers),
                                in.host_avail_bytes, g_host_pinned_inflight,
                                int64_t(em_est.pinned_host_total_bytes), in.host_floor_bytes);
                    }
                }
                if (mode != LLAMA_KV_TIER_EMERGENCY_REFUSED) {
                    emergency                    = true;
                    release_first                = mode == LLAMA_KV_TIER_EMERGENCY_RELEASE_FIRST;
                    dec.action                   = LLAMA_KV_TIER_ACT_BEGIN_CUTOVER;
                    dec.next_stage               = LLAMA_KV_TIER_STAGE2_CUTOVER;
                    dec.budget_infeasible        = false;
                    dec.target_hot_units         = hot;
                    dec.target_hot_cells         = int64_t(hot) * int64_t(e.spec.unit_cells);
                    dec.stage_units              = stage_u;
                    dec.enable_admit_2hit        = planned && stage_u > 0 && em.enable_admit_2hit;
                    dec.urgent_evac              = true;
                    dec.evac_quantum_bytes       = int64_t(st.vmm_mapped);
                    dec.planned_pinned_bytes     = int64_t(em_est.pinned_host_total_bytes);
                    dec.why = "emergency cutover (free " + std::to_string(dfree >> 20) + " MiB): target " +
                            std::to_string(hot) + " hot units, stage " + std::to_string(stage_u) +
                            (release_first ? ", Stage 1 pages released first" : "");
                    probation_slots              = 0;
                    g_host_pinned_inflight      += dec.planned_pinned_bytes;
                    reserved_host_bytes          = dec.planned_pinned_bytes;
                }
            }
        }
        // Stage 1 cannot take its next step and a cutover was refused, so the prompt would fail. First let the cutover's own
        // memory borrow from the reserve; if the card holds fewer cells than the default floor, plan again with a smaller one:
        // without LSA the floor only keeps replies fast. A floor from the environment is kept; caches with a hot ceiling and
        // LSA or QSA layers are not touched.
        if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && dec.budget_infeasible && clamped_need > e.mapped_groups &&
                next_growth_bytes > headroom && !e.lsa_active && !e.has_hot_ceiling &&
                (e.tight_cutover || entry_floor_cells == cfg.floor_cells)) {
            const bool    room    = !e.tight_cutover && dec.budget_cells >= probe_min_cells;
            const int64_t floor_c = room ? entry_floor_cells : cfg.floor_explicit ? 0 :
                    llama_kv_tier_smaller_floor(entry_floor_cells, dec.budget_cells, sinks_cells, entry_window_cells, e.spec.record_cells);
            if (floor_c > 0) {
                if (!room) {
                    LLAMA_LOG_WARN("%s: [KV-TIER] the card has room for %lld cells, too few for the %lld it should keep: older cells go to host memory with at "
                            "least %lld on the card, replies get slower (LLAMA_KV_TIER_FLOOR_CELLS sets this number; a smaller --ctx-size or more "
                            "free VRAM avoids it)\n", __func__, (long long) dec.budget_cells, (long long) probe_min_cells, (long long) floor_c);
                }
                e.floor_cells   = floor_c;
                e.tight_cutover = true;
                return evaluate(kv_size_cells, n_kv_cells, n_sealed_records, groups_needed, n_active_streams,
                        keep_cur_cells, sinks_cells, tail_window_cells, fallback_be, lsa_window_cells);
            }
        }
        auto try_stage1_grow_capped = [&](const char * reason, bool allow_soft_ceiling_override = false,
                llama_kv_tier_reject_code vram_reject_code = LLAMA_KV_TIER_REJECT_VRAM_CAP) -> bool {
            if (clamped_need <= e.mapped_groups) {
                return true;
            }
            const int64_t late = kv_tier_late_bytes(e.margin_off);
            if (next_growth_bytes > headroom && kv_tier_drop_margin(e, cfg, e.total_vram, kv_cap_now)) { // host RAM veto, failed cutover
                headroom = std::max<int64_t>(0, dfree_all + late - kv_tier_sync_entry_reserve(e, cfg, e.total_vram, kv_cap_now, /*sync_backend=*/false));
            }
            const uint32_t rec_cells = std::max<uint32_t>(1u, e.spec.record_cells);
            const bool relax_soft = (allow_soft_ceiling_override || e.soft_ceiling_relaxed) &&
                    e.has_hot_ceiling && !e.hot_ceiling_explicit;
            const bool enforce_ceil = e.has_hot_ceiling && !relax_soft;
            const bool would_breach_ceil = kv_tier_exceeds_explicit_ceiling(e, clamped_need) ||
                (e.hot_ceiling_cells > 0 && int64_t(clamped_need) > e.hot_ceiling_cells / int64_t(rec_cells));
            if (relax_soft && would_breach_ceil && !e.soft_ceiling_relaxed) {
                e.soft_ceiling_relaxed = true;
                LLAMA_LOG_WARN("%s: [KV-TIER] %s: relaxing auto soft hot ceiling (%lld cells) to grow Stage 1 within VRAM cap (headroom %.1f MiB)\n",
                        __func__, reason, (long long) e.hot_ceiling_cells, double(headroom) / (1024.0 * 1024.0));
            }
            if ((enforce_ceil && would_breach_ceil) ||
                !llama_kv_tier_stage1_growth_allowed(
                    int64_t(clamped_need), rec_cells, e.hot_ceiling_cells, next_growth_bytes, headroom, enforce_ceil)) {
                if (enforce_ceil && would_breach_ceil) {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 growth to %u groups (%lld cells) would breach %s hot ceiling (%lld cells); rejecting\n",
                            __func__, reason, clamped_need,
                            (long long) (int64_t(clamped_need) * int64_t(rec_cells)),
                            e.hot_ceiling_explicit ? "explicit" : "auto",
                            (long long) e.hot_ceiling_cells);
                    set_last_reject(LLAMA_KV_TIER_REJECT_HOT_CEILING);
                } else {
                    LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 growth to %u groups (+%.1f MiB) would breach VRAM cap (headroom %.1f MiB); rejecting [%s]\n",
                            __func__, reason, clamped_need,
                            double(next_growth_bytes) / (1024.0 * 1024.0), double(headroom) / (1024.0 * 1024.0), dec.why.c_str());
                    set_last_reject(vram_reject_code);
                }
                return false;
            }
            auto map_fn = reinterpret_cast<kv_tier_map_groups_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_map_groups"));
            // the backend reads the free memory again and may find less than was planned with: once more without the margin
            if (map_fn && (map_fn(e.buf, clamped_need, be) ||
                    (kv_tier_drop_margin(e, cfg, e.total_vram, kv_cap_now) && map_fn(e.buf, clamped_need, be)))) {
                e.mapped_groups = clamped_need;
                if (e.mapped_groups > e.boot_groups) {
                    e.boot_groups = 0;
                }
                return true;
            }
            LLAMA_LOG_ERROR("%s: [KV-TIER] %s: Stage 1 VMM map to %u groups failed (OOM)\n", __func__, reason, clamped_need);
            set_last_reject(vram_reject_code);
            return false;
        };

        if (dec.action != LLAMA_KV_TIER_ACT_NONE) {
            e.last_headroom_ok = false;
            e.last_probe_us    = 0;
        }
        if (dec.action == LLAMA_KV_TIER_ACT_NONE) {
            if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
                e.last_headroom_ok = false;
                // R4-H2: Reject incompatible explicit ceiling configurations BEFORE allowing any Stage 1 growth!
                // If the ceiling itself is valid and Stage 1 already holds every required group within the ceiling
                // (zero new VMM pages needed), warn instead of failing the batch on transient external VRAM dips.
                const int64_t total_u_e = int64_t(e.total_records) * int64_t(u_per_rec);
                const bool ceiling_incompatible = e.has_hot_ceiling && (
                        e.hot_ceiling_cells <= 0 ||
                        !llama_kv_tier_ceiling_fits_floor(probe_min_cells, e.hot_ceiling_cells, e.spec.unit_cells, total_u_e));
                if (dec.budget_infeasible && e.has_hot_ceiling) {
                    if (ceiling_incompatible) {
                        LLAMA_LOG_ERROR("%s: [KV-TIER] %s (hot_ceiling_cells=%lld)\n",
                                __func__, dec.why.c_str(), (long long) e.hot_ceiling_cells);
                        set_last_reject(LLAMA_KV_TIER_REJECT_HOT_CEILING);
                        all_ok = false;
                    } else if (!e.hot_ceiling_explicit) {
                        if (clamped_need > e.mapped_groups) {
                            if (!try_stage1_grow_capped("infeasible cutover", /*allow_soft_ceiling_override=*/true)) {
                                all_ok = false;
                            }
                        } else {
                            LLAMA_LOG_WARN("%s: [KV-TIER] %s (auto soft hot_ceiling_cells=%lld); keeping existing Stage 1 mapping (%u groups)\n",
                                    __func__, dec.why.c_str(), (long long) e.hot_ceiling_cells, e.mapped_groups);
                        }
                    } else if (cfg.emergency_cutover && clamped_need > e.mapped_groups &&
                            !kv_tier_exceeds_explicit_ceiling(e, clamped_need)) {
                        if (!try_stage1_grow_capped("infeasible cutover")) {
                            all_ok = false;
                        }
                    } else if (clamped_need > e.mapped_groups || kv_tier_exceeds_explicit_ceiling(e, clamped_need)) {
                        LLAMA_LOG_ERROR("%s: [KV-TIER] %s (hot_ceiling_cells=%lld)\n",
                                __func__, dec.why.c_str(), (long long) e.hot_ceiling_cells);
                        set_last_reject(LLAMA_KV_TIER_REJECT_HOT_CEILING);
                        all_ok = false;
                    } else {
                        LLAMA_LOG_WARN("%s: [KV-TIER] %s (hot_ceiling_cells=%lld); keeping existing Stage 1 mapping (%u groups)\n",
                                __func__, dec.why.c_str(), (long long) e.hot_ceiling_cells, e.mapped_groups);
                    }
                } else if (clamped_need > e.mapped_groups) {
                    if (!try_stage1_grow_capped(dec.budget_infeasible ? "infeasible cutover" : "Stage 1 grow",
                            /*allow_soft_ceiling_override=*/dec.budget_infeasible)) {
                        all_ok = false;
                    }
                } else if (fast_path && !dec.budget_infeasible && int64_t(dfree) > eff_res_now + eff_span_now) {
                    e.last_probe_us    = now_us;
                    e.last_headroom_ok = true;
                }
            } else if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                auto pol_fn = reinterpret_cast<kv_tier_update_policy_fn>(
                        kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_update_policy"));
                if (pol_fn) {
                    // SJ-KVaRN sink rows already live permanently on-card in dedicated sink rows (not in body records).
                    // GH #252: never enable 2-hit admission when the Stage 3 buffer has no staging slots.
                    pol_fn(e.buf, dec.protect, dec.enable_admit_2hit && (st.stage_units > 0u), 0u);
                }
                // R4-H4 + WDDM jitter debounce: Shrink as far as the hard cell floor permits whenever
                // target_hot_units reclaims >= 1 physical 2 MiB VMM page (requiring either a severe deficit
                // or 2 consecutive pressure samples so 1-step Windows WDDM jitter never shrinks permanently).
                if (dec.target_hot_units > 0 && st.active_slots > 0 && dec.target_hot_units < st.active_slots) {
                    if (llama_kv_tier_stage3_should_shrink(
                            int64_t(dfree), dec.eff_reserve_bytes, e.stage3_pressure_streak)) {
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
                    } else {
                        LLAMA_LOG_DEBUG("%s: [KV-TIER] Stage 3 transient VRAM dip (free=%.0f MiB vs reserve=%.0f MiB, streak=%u); deferring shrink\n",
                                __func__, double(dfree) / (1024.0 * 1024.0),
                                double(dec.eff_reserve_bytes) / (1024.0 * 1024.0), e.stage3_pressure_streak);
                    }
                } else {
                    if (int64_t(dfree) >= dec.eff_reserve_bytes) {
                        e.stage3_pressure_streak = 0;
                    }
                    if (dec.budget_infeasible) {
                        const uint32_t s = e.stage3_pressure_streak++;
                        if (s == 0u || (s & 63u) == 0u) {
                            LLAMA_LOG_WARN("%s: [KV-TIER] Stage 3 VRAM pressure below reserve at hard floor (%u active slots)\n",
                                    __func__, st.active_slots);
                        }
                    }
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_HOST_RAM_VETO) {
            if (!e.host_veto_warned) {
                e.host_veto_warned = true;
                LLAMA_LOG_WARN("%s: [KV-TIER] %s\n", __func__, dec.why.c_str());
                if (llama_kv_tier_host_mem_available() < 0) {
                    LLAMA_LOG_WARN("%s: [KV-TIER] host RAM availability cannot be read, so the cold-tier cutover is refused and Stage 1 can only "
                            "grow to the VRAM cap (not --ctx-size). Freeing RAM or lowering LLAMA_KV_TIER_HOST_FLOOR_MIB does not help while "
                            "the probe is unavailable: restore the memory probe (/proc/meminfo on Linux) or start with --kv-tier off\n", __func__);
                } else {
                    LLAMA_LOG_WARN("%s: [KV-TIER] if host RAM stays this low, Stage 1 can only grow to the VRAM cap, so context may stop "
                            "growing there (not at --ctx-size); the cutover is retried when RAM recovers. Options: free host RAM, lower "
                            "LLAMA_KV_TIER_HOST_FLOOR_MIB, or start with --kv-tier off while host RAM is free\n", __func__);
                }
            }
            // R2-H1 + GH #233: Allow Stage 1 growth within the hard VRAM cap headroom
            // (relaxing an auto/default soft ceiling, while preserving explicit --kv-gpu-tokens caps)!
            if (!try_stage1_grow_capped("host RAM floor veto", /*allow_soft_ceiling_override=*/true,
                    LLAMA_KV_TIER_REJECT_HOST_RAM_VETO_VRAM)) {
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
                p.meta_records     = clamped_need; // covered by begin_cutover itself, or it rolls back and stays in Stage 1
                p.probation_slots  = probation_slots;
                p.admit_win        = cfg.admit_win;
                p.release_first    = release_first;
                cutover_started = begin_fn(e.buf, &p);
            }
            // one warning per episode: the later tries of it fail silently
            const bool first_failure = !emergency || e.emergency_fail_us == 0;
            if (emergency) {
                e.emergency_fail_us   = cutover_started ? 0 : ggml_time_us();
                e.emergency_fail_free = int64_t(dfree);
            }
            if (reserved_host_bytes > 0) {
                llama_kv_tier_release_host_ram(reserved_host_bytes);
            }
            if (cutover_started) {
                llama_kv_tier_stats st2{};
                if (stats_fn(e.buf, &st2)) {
                    e.stage            = st2.stage;
                    e.mapped_groups    = st2.mapped_groups;
                    e.pinned_committed = int64_t(st2.pinned_host_bytes);
                    g_host_pinned_committed.fetch_add(e.pinned_committed, std::memory_order_acq_rel);
                }
                LLAMA_LOG_WARN("%s: [KV-TIER] %s (pinned %.1f MiB, chunked=%d)\n",
                        __func__, dec.why.c_str(),
                        double(e.pinned_committed) / (1024.0 * 1024.0), st2.chunked_pin ? 1 : 0);
                if (draft_room > 0) {
                    LLAMA_LOG_INFO("%s: [KV-TIER] %.0f MiB more are free and kept for the prompt buffer of the draft model\n",
                            __func__, double(draft_room) / (1024.0 * 1024.0));
                }
                LLAMA_LOG_WARN("%s: [KV-TIER] budget: hot_slots=%u stage_n=%u probation_slots=%u (asked %u) probation_mib=%.1f protect=%u admit_win=%u heads=%u strip_bytes=%zu%s\n",
                        __func__, st2.active_slots, st2.stage_units, st2.probation_slots, cfg.probation_slots,
                        double(st2.probation_bytes) / (1024.0 * 1024.0), st2.protect, st2.admit_win, e.spec.heads_local, llama_kv_tier_strip_bytes(e.spec),
                        st2.probation_slots >= cfg.probation_slots ? "" : st2.stage_units == 0 ? " (no probation without a stage)" : " (probation limited by the VRAM left after the hot slots and the stage)");
                if (step_fn) {
                    // R3-H1 + R4-H5: If n_sealed_records == 0 (e.g. fresh restore cutover), commit directly to Stage 3
                    // with 0 D2H traffic instead of extending Stage 2 VMM!
                    bool need_urgent = dec.urgent_evac || (n_sealed_records == 0);
                    // released pages stay released: nothing is mapped again before the Stage 3 commit
                    if (!release_first && !inplace && n_sealed_records > 0 && clamped_need > e.mapped_groups) {
                        size_t dfree2 = 0, dtotal2 = 0;
                        llama_kv_tier_dev_memory(e.dev, &dfree2, &dtotal2, e.margin_off);
                        const int64_t post_headroom = std::max<int64_t>(0, int64_t(dfree2) - dec.eff_reserve_bytes);
                        int64_t post_growth = next_growth_bytes;
                        llama_kv_tier_budget_est post_est{};
                        if (est_fn && est_fn(e.buf, st2.active_slots, st2.stage_units, clamped_need, &post_est)) {
                            post_growth = int64_t(post_est.vmm_growth_delta_bytes);
                        }
                        auto ext_fn = reinterpret_cast<kv_tier_extend_s2_vmm_fn>(
                                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
                        const uint32_t rec_cells = std::max<uint32_t>(1u, e.spec.record_cells);
                        if (llama_kv_tier_stage1_growth_allowed(int64_t(clamped_need), rec_cells,
                                    e.hot_ceiling_cells, post_growth, post_headroom, e.hot_ceiling_explicit) &&
                                ext_fn && ext_fn(e.buf, clamped_need, be)) {
                            e.mapped_groups = clamped_need;
                        } else {
                            need_urgent = true;
                        }
                    }
                    const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, need_urgent, be);
                    if (done) {
                        e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                        kv_tier_log_cutover_complete(e.dev, eff_res_now, late_cutover_on(e));
                    } else if ((!inplace && clamped_need > e.mapped_groups) || (stats_fn(e.buf, &st2) && st2.parked)) {
                        set_last_reject(LLAMA_KV_TIER_REJECT_CUTOVER_FAILED);
                        all_ok = false;
                    }
                }
            } else if (llama_kv_tier_stats st3{}; release_first && stats_fn(e.buf, &st3) && st3.parked) {
                // the cells are in host memory and the pages are gone: no compute until the card allocations succeed
                e.stage = st3.stage;
                LLAMA_LOG_ERROR("%s: [KV-TIER] the released memory was taken before the move could use it; the cache is kept in "
                        "host memory and the move is finished when the card has room\n", __func__);
                set_last_reject(LLAMA_KV_TIER_REJECT_CUTOVER_FAILED);
                all_ok = false;
            } else {
                // R2-H1 + GH #233: Cutover failed — allow Stage 1 fallback growth within hard VRAM cap headroom!
                if (first_failure) {
                    LLAMA_LOG_WARN("%s: [KV-TIER] Stage 2 cutover begin failed; checking capped Stage 1 fallback\n", __func__);
                }
                if (!try_stage1_grow_capped("cutover begin failed", /*allow_soft_ceiling_override=*/true,
                        LLAMA_KV_TIER_REJECT_CUTOVER_FAILED)) {
                    all_ok = false;
                }
            }
            continue;
        }

        if (dec.action == LLAMA_KV_TIER_ACT_STEP_CUTOVER || dec.action == LLAMA_KV_TIER_ACT_FINISH_CUTOVER) {
            auto step_fn = reinterpret_cast<kv_tier_step_cutover_fn>(
                    kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_step_cutover"));
            if (step_fn) {
                bool need_urgent = dec.urgent_evac || forced;
                if (!st.parked && !inplace && clamped_need > e.mapped_groups) {
                    auto ext_fn = reinterpret_cast<kv_tier_extend_s2_vmm_fn>(
                            kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_extend_stage2_vmm"));
                    const uint32_t rec_cells = std::max<uint32_t>(1u, e.spec.record_cells);
                    if (llama_kv_tier_stage1_growth_allowed(int64_t(clamped_need), rec_cells,
                                e.hot_ceiling_cells, next_growth_bytes, headroom, e.hot_ceiling_explicit) &&
                            ext_fn && ext_fn(e.buf, clamped_need, be)) {
                        e.mapped_groups = clamped_need;
                    } else {
                        need_urgent = true;
                    }
                }
                const bool done = step_fn(e.buf, size_t(dec.evac_quantum_bytes), n_sealed_records, need_urgent, be);
                if (done) {
                    e.stage = LLAMA_KV_TIER_STAGE3_HYBRID;
                    kv_tier_log_cutover_complete(e.dev, eff_res_now, late_cutover_on(e));
                } else {
                    llama_kv_tier_stats st4{};
                    if ((!inplace && clamped_need > e.mapped_groups) || (stats_fn(e.buf, &st4) && st4.parked)) {
                        set_last_reject(LLAMA_KV_TIER_REJECT_CUTOVER_FAILED);
                        all_ok = false;
                    }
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
        int64_t sinks_cells, int64_t tail_window_cells, ggml_backend * fallback_be,
        int64_t lsa_window_cells) {
    if (entries.empty() || groups_needed == 0) {
        return true;
    }
    // R5-H3: First complete any pre-existing Stage 2 evacuation cleanly to Stage 3 (preserving all live peer records)!
    for (auto & e : entries) {
        if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM || e.mapped_groups > e.boot_groups) {
            e.boot_groups = 0;
        }
        e.last_probe_us    = 0;
        e.last_headroom_ok = false;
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
            /*n_active_streams=*/1u, /*keep_cur_cells=*/0, sinks_cells, tail_window_cells, fallback_be, lsa_window_cells)) {
        return false;
    }
    // If evaluate() entered Stage 2 with live_sealed_recs > 0, drain remaining D2H quanta to commit Stage 3
    // before state_read_data() begins writing the restored checkpoint body!
    for (auto & e : entries) {
        if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM || e.mapped_groups > e.boot_groups) {
            e.boot_groups = 0;
        }
        e.last_probe_us    = 0;
        e.last_headroom_ok = false;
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
    const auto & cfg = llama_kv_tier_cfg();
    for (auto & e : entries) {
        // Reconcile post-attach baseline (compute buffers / LSA index / drafter) BEFORE resetting VMM
        // so synced_hard_reserve reflects true post-load headroom on tight cards!
        if (e.dev != nullptr && e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && e.mapped_groups <= e.boot_groups) {
            size_t dfree = 0, dtotal = 0;
            llama_kv_tier_dev_memory(e.dev, &dfree, &dtotal, e.margin_off);
            if (dtotal > 0) {
                e.total_vram = int64_t(dtotal);
            }
            const int64_t kv_cap_e = int64_t(e.total_records) * int64_t(std::max<uint32_t>(1u, e.spec.record_cells));
            kv_tier_reconcile_post_load_baseline(e, cfg, int64_t(dfree), e.total_vram, kv_cap_e);
        }
        // The next chat starts with the margin again, but only once the reset has its pages: they are mapped against the reserve
        const auto margin_back = [&]() {
            if (e.margin_off) {
                e.margin_off = false;
                e.baseline_free = e.baseline_free < 0 ? e.baseline_free : std::max<int64_t>(0, e.baseline_free - kv_tier_late_bytes(false));
                kv_tier_sync_entry_reserve(e, cfg, e.total_vram, int64_t(e.total_records) * int64_t(std::max<uint32_t>(1u, e.spec.record_cells)), /*sync_backend=*/true);
            }
        };
        const uint32_t req_init = (e.init_groups > 0 && initial_groups > 0)
                ? std::min(initial_groups, e.init_groups)
                : (initial_groups > 0 ? initial_groups : e.init_groups);
        const uint32_t entry_init = llama_kv_tier_boot_groups_capped(
                req_init, e.total_records, e.spec.record_cells, e.hot_ceiling_cells);
        // Fast no-op when already at exact Stage 1 boot share (preserves e.boot_groups for post-drafter reconcile).
        if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && e.mapped_groups == entry_init && e.pinned_committed == 0) {
            e.last_sealed_recs       = 0;
            e.s2_growth_rate         = 0;
            e.stage3_pressure_streak = 0;
            e.emergency_fail_us      = 0;
            e.host_veto_warned       = false;
            e.soft_ceiling_relaxed   = false;
            e.last_probe_us          = 0;
            e.last_headroom_ok       = false;
            margin_back();
            continue;
        }
        if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM || e.mapped_groups > e.boot_groups) {
            e.boot_groups = 0;
        }
        e.last_probe_us    = 0;
        e.last_headroom_ok = false;
        ggml_backend * be = e.owning_be ? e.owning_be : fallback_be;
        auto reset_fn = reinterpret_cast<kv_tier_reset_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_reset_to_stage1"));
        auto stats_fn = reinterpret_cast<kv_tier_get_stats_fn>(
                kv_tier_proc(e.dev, "ggml_backend_cuda_kv_tier_get_stats"));
        bool ok = true;
        if (reset_fn) {
            ok = reset_fn(e.buf, entry_init, be);
        }
        if (e.pinned_committed > 0) {
            g_host_pinned_committed.fetch_sub(e.pinned_committed, std::memory_order_acq_rel);
            e.pinned_committed = 0;
        }
        e.last_sealed_recs       = 0;
        e.s2_growth_rate         = 0;
        e.stage3_pressure_streak = 0;
        e.emergency_fail_us      = 0;
        e.stage                  = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        e.host_veto_warned       = false;
        e.soft_ceiling_relaxed   = false;
        e.last_probe_us          = 0;
        e.last_headroom_ok       = false;
        // R2-H6: Always query live surviving mapped_groups from backend stats (never fabricate initial_groups on failure!).
        llama_kv_tier_stats st{};
        if (stats_fn && stats_fn(e.buf, &st)) {
            e.mapped_groups = st.mapped_groups;
            e.stage         = st.stage;
        } else {
            e.mapped_groups = ok ? entry_init : 0u;
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: [KV-TIER] reset to Stage 1 (%u initial groups) failed; surviving mapped_groups=%u\n",
                    __func__, entry_init, e.mapped_groups);
            all_ok = false;
        } else {
            margin_back();
        }
    }
    return all_ok;
}

bool llama_kv_tier_runtime::late_cutover_on(const entry & e) const {
    const int mode = late_cutover_test_ >= 0 ? late_cutover_test_ : llama_kv_tier_cfg().late_cutover;
    return mode >= 2 || (mode == 1 && !e.lsa_active && !e.has_hot_ceiling);
}

bool llama_kv_tier_runtime::late_cutover_any() const {
    return std::any_of(entries.begin(), entries.end(), [this](const entry & e) { return late_cutover_on(e); });
}

void llama_kv_tier_runtime::set_test_overrides(
        int64_t ceiling_cells, int64_t floor_cells, int64_t host_avail_override,
        bool ceiling_explicit, int64_t free_vram_override) {
    host_avail_override_ = host_avail_override;
    free_vram_override_  = free_vram_override;
    for (auto & e : entries) {
        if (ceiling_cells >= 0) {
            e.hot_ceiling_cells    = ceiling_cells;
            e.has_hot_ceiling      = (ceiling_cells > 0);
            e.hot_ceiling_explicit = e.has_hot_ceiling && ceiling_explicit;
            e.soft_ceiling_relaxed = false;
        }
        if (floor_cells >= 0) {
            e.floor_cells = floor_cells;
        }
        e.last_probe_us    = 0;
        e.last_headroom_ok = false;
    }
}
