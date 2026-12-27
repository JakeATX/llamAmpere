#pragma once

// Planner for page-locking a subset of the host expert layers when pinning all of them would leave the OS short of RAM.
// Pure C++17, no ggml or CUDA dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

enum class llama_moe_pin_order { hot = 0, front = 1, back = 2 };

inline const char * llama_moe_pin_order_name(llama_moe_pin_order order) {
    return order == llama_moe_pin_order::front ? "front" : order == llama_moe_pin_order::back ? "back" : "hot";
}

struct llama_moe_pin_layer_cand {
    int32_t layer_idx   = -1;
    size_t  bytes       = 0;
    double  heat_weight = 1.0; // profile heat times the number of visits per token
};

struct llama_moe_host_pin_config {
    // LLAMA_MOE_HOST_PIN_BUDGET_GIB / _LAYERS / _RESERVE_MIB / _ORDER / _WINDOWS; a rejected value is left unset
    double   budget_gib  = 0.0;
    uint64_t max_layers  = 0;
    uint64_t reserve_mib = 0;
    llama_moe_pin_order order = llama_moe_pin_order::hot;
    bool windows_opt_in = false;

    bool has_budget  = false;
    bool has_layers  = false;
    bool has_reserve = false;

    bool budget_invalid  = false;
    bool layers_invalid  = false;
    bool reserve_invalid = false;
    bool order_invalid   = false;
    bool windows_invalid = false;

    // platform and loader state
#ifdef _WIN32
    bool is_windows = true;
#else
    bool is_windows = false;
#endif
    bool use_mmap      = true;
    bool no_host       = false;
    bool no_alloc      = false;
    bool has_host_buft = true;
    size_t n_devices   = 1;

    bool explicitly_requested() const { return has_budget || has_layers || has_reserve; }

    bool any_invalid() const {
        return budget_invalid || layers_invalid || reserve_invalid || order_invalid || windows_invalid;
    }

    static bool parse_uint(const char * s, uint64_t & out) {
        uint64_t v = 0;
        if (*s == '\0') {
            return false;
        }
        for (; *s; ++s) {
            if (*s < '0' || *s > '9') {
                return false;
            }
            const uint64_t d = (uint64_t) (*s - '0');
            if (v > (UINT64_MAX - d) / 10) {
                return false;
            }
            v = v * 10 + d;
        }
        out = v;
        return true;
    }

    static bool parse_nonneg(const char * s, double & out) {
        // decimal notation only: no sign, blanks, hex, inf or nan
        if (!((*s >= '0' && *s <= '9') || *s == '.') || s[std::strspn(s, "0123456789.eE+-")] != '\0') {
            return false;
        }
        char * end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0) {
            return false;
        }
        out = v;
        return true;
    }

    // get(name) returns the value or nullptr; an empty value counts as unset
    template <typename Getter>
    static llama_moe_host_pin_config parse(Getter && get) {
        llama_moe_host_pin_config cfg;
        const auto value = [&](const char * name) -> const char * {
            const char * v = get(name);
            return v && *v ? v : nullptr;
        };
        if (const char * v = value("LLAMA_MOE_HOST_PIN_BUDGET_GIB")) {
            cfg.has_budget     = parse_nonneg(v, cfg.budget_gib);
            cfg.budget_invalid = !cfg.has_budget;
        }
        if (const char * v = value("LLAMA_MOE_HOST_PIN_LAYERS")) {
            cfg.has_layers     = parse_uint(v, cfg.max_layers);
            cfg.layers_invalid = !cfg.has_layers;
        }
        if (const char * v = value("LLAMA_MOE_HOST_PIN_RESERVE_MIB")) {
            cfg.has_reserve     = parse_uint(v, cfg.reserve_mib);
            cfg.reserve_invalid = !cfg.has_reserve;
        }
        if (const char * v = value("LLAMA_MOE_HOST_PIN_ORDER")) {
            if (std::strcmp(v, "front") == 0) {
                cfg.order = llama_moe_pin_order::front;
            } else if (std::strcmp(v, "back") == 0) {
                cfg.order = llama_moe_pin_order::back;
            } else {
                cfg.order_invalid = std::strcmp(v, "hot") != 0;
            }
        }
        if (const char * v = value("LLAMA_MOE_HOST_PIN_WINDOWS")) {
            cfg.windows_opt_in  = std::strcmp(v, "1") == 0;
            cfg.windows_invalid = !cfg.windows_opt_in && std::strcmp(v, "0") != 0;
        }
        return cfg;
    }

    static llama_moe_host_pin_config from_env() {
        return parse([](const char * name) -> const char * { return std::getenv(name); });
    }
};

// installed physical RAM, 0 if unknown (llama-moe-host-pin-plan.cpp)
size_t llama_moe_host_total_ram_bytes();

// Windows WDDM caps total page-locked memory near ~50% of physical RAM, shared across DWM, the CUDA driver,
// output/sampling/prompt host buffers, and CUDA graph descriptors. Keep [PINHOST] auto below 50% by at least
// max(1.5 GiB, 4% of physical RAM): 2.50 GiB on 8 GiB, 6.50 GiB on 16 GiB, 14.50 GiB on 32 GiB (14.46 GiB on
// 32,696 MiB), 29.44 GiB on 64 GiB, 58.88 GiB on 128 GiB. Returns 0 when total_ram is 0 (unknown) or <= 3 GiB.
inline size_t llama_ink_host_wddm_pin_cap(size_t total_ram) {
    if (total_ram == 0) {
        return 0;
    }
    const uint64_t total      = (uint64_t) total_ram;
    const uint64_t half       = total / 2;
    const uint64_t min_margin = 1536ull << 20; // 1.5 GiB
    const uint64_t pct_margin = (total / 100) * 4 + ((total % 100) * 4) / 100;
    const uint64_t margin     = (std::max)(min_margin, pct_margin);
    return half > margin ? (size_t) (half - margin) : 0;
}

struct llama_ink_host_auto_check {
    bool   ok          = false;
    bool   avail_ok    = false;
    bool   wddm_capped = false;
    size_t wddm_cap    = 0;
    double need_bytes  = 0.0;
};

// Pure decision helper for [PINHOST] auto sizing (shared by mmap load and post-load prepare).
// check_avail_with_bytes = true before allocating the direct buffer (mmap path: need = bytes + headroom),
// false after the direct buffer is already resident in RAM (post-load prepare: need = headroom).
inline llama_ink_host_auto_check llama_ink_host_auto_fit(
        size_t bytes, size_t avail_ram, size_t total_ram, double headroom_bytes,
        bool check_avail_with_bytes, bool is_windows) {
    llama_ink_host_auto_check res;
    res.need_bytes  = (check_avail_with_bytes ? (double) bytes : 0.0) + headroom_bytes;
    res.avail_ok    = (double) avail_ram >= res.need_bytes;
    res.wddm_cap    = is_windows ? llama_ink_host_wddm_pin_cap(total_ram) : 0;
    res.wddm_capped = is_windows && total_ram > 0 && bytes > res.wddm_cap;
    res.ok          = res.avail_ok && !res.wddm_capped;
    return res;
}

struct llama_moe_pin_budget {
    size_t budget            = 0;
    size_t effective_reserve = 0;
    size_t avail_safe        = 0;
    size_t ratio_cap         = 0;
    bool   windows_blocked   = false;
};

inline llama_moe_pin_budget compute_safe_pin_budget_bytes(const llama_moe_host_pin_config & cfg, size_t ram_total,
        size_t avail_ram, size_t already_pinned_bytes) {
    const uint64_t gib = 1ull << 30;
    const auto clamp = [](uint64_t v) { return v > SIZE_MAX ? SIZE_MAX : (size_t) v; };

    llama_moe_pin_budget res;

    const uint64_t total = ram_total;
    uint64_t reserve;
    if (total <= 36 * gib) {
        reserve = (std::max)(6 * gib, total / 4);
    } else if (total <= 72 * gib) {
        reserve = (std::max)(8 * gib, total / 100 * 18);
    } else {
        reserve = (std::max)(8 * gib, total / 10);
    }
    if (cfg.has_reserve) {
        const uint64_t user = cfg.reserve_mib > (UINT64_MAX >> 20) ? UINT64_MAX : cfg.reserve_mib << 20;
        reserve = (std::max)(reserve, user);
    }
    res.effective_reserve = clamp(reserve);

    if (cfg.is_windows && !cfg.windows_opt_in) {
        res.windows_blocked = true;
        return res;
    }
    if (cfg.no_alloc || cfg.no_host || !cfg.has_host_buft) {
        return res;
    }

    const size_t max_pin_total = cfg.is_windows ? ram_total / 10 * 4 : ram_total / 2;
    size_t avail = avail_ram;
    if (cfg.is_windows) {
        // WDDM commits registered pages late, so free RAM does not show them yet
        avail = avail > already_pinned_bytes ? avail - already_pinned_bytes : 0;
    }
    res.avail_safe = avail > res.effective_reserve ? avail - res.effective_reserve : 0;
    res.ratio_cap  = max_pin_total > already_pinned_bytes ? max_pin_total - already_pinned_bytes : 0;

    size_t budget = (std::min)(res.avail_safe, res.ratio_cap);
    if (cfg.has_budget) {
        const double want = cfg.budget_gib * (double) gib;
        if (want < (double) budget) {
            budget = (size_t) want;
        }
    }
    res.budget = budget / (std::max)((size_t) 1, cfg.n_devices);
    return res;
}

struct llama_moe_pin_plan {
    std::vector<int32_t> selected_layers; // priority order
    std::vector<size_t>  selected_bytes;  // parallel to selected_layers
    std::vector<int32_t> skipped_layers;
    std::vector<int32_t> reverted_layers;
    size_t planned_bytes     = 0;
    size_t budget_bytes      = 0;
    bool   fallback_triggered = false;

    // alloc_layer(layer_idx, bytes) -> bool; the first failure drops that layer and all after it
    template <typename AllocFn>
    size_t execute_alloc(AllocFn && alloc_layer) {
        size_t done = 0;
        size_t n    = 0;
        for (; n < selected_layers.size(); ++n) {
            if (!alloc_layer(selected_layers[n], selected_bytes[n])) {
                fallback_triggered = true;
                reverted_layers.insert(reverted_layers.end(), selected_layers.begin() + n, selected_layers.end());
                break;
            }
            done += selected_bytes[n];
        }
        selected_layers.resize(n);
        selected_bytes.resize(n);
        planned_bytes = done;
        return done;
    }
};

// whole layers, greedily in priority order; max_layers = SIZE_MAX means no cap
inline llama_moe_pin_plan plan_moe_host_pinning(const std::vector<llama_moe_pin_layer_cand> & cands, size_t budget_bytes,
        size_t max_layers, llama_moe_pin_order order) {
    std::vector<llama_moe_pin_layer_cand> sorted;
    sorted.reserve(cands.size());
    for (llama_moe_pin_layer_cand c : cands) {
        if (c.bytes == 0 || c.layer_idx < 0) {
            continue;
        }
        if (!std::isfinite(c.heat_weight) || c.heat_weight < 0.0) {
            c.heat_weight = 0.0;
        }
        sorted.push_back(c);
    }

    std::stable_sort(sorted.begin(), sorted.end(),
            [order](const llama_moe_pin_layer_cand & a, const llama_moe_pin_layer_cand & b) {
        long double ka = a.heat_weight;
        long double kb = b.heat_weight;
        if (order == llama_moe_pin_order::hot) {
            // heat per byte, cross-multiplied
            ka *= (long double) b.bytes;
            kb *= (long double) a.bytes;
        }
        if (ka > kb) {
            return true;
        }
        if (kb > ka) {
            return false;
        }
        return order == llama_moe_pin_order::back ? a.layer_idx > b.layer_idx : a.layer_idx < b.layer_idx;
    });

    llama_moe_pin_plan plan;
    plan.budget_bytes = budget_bytes;
    for (const auto & c : sorted) {
        if (plan.selected_layers.size() < max_layers && c.bytes <= budget_bytes - plan.planned_bytes) {
            plan.selected_layers.push_back(c.layer_idx);
            plan.selected_bytes.push_back(c.bytes);
            plan.planned_bytes += c.bytes;
        } else {
            plan.skipped_layers.push_back(c.layer_idx);
        }
    }
    return plan;
}
