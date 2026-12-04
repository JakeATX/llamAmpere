// fork (ELASTICMEM): per-device VRAM ledger and unified give-back chain.

#include "llama-vram-ledger.h"

#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

size_t llama_vram_ledger::dev_free(ggml_backend_dev_t dev) {
    size_t free = 0, total = 0;
    if (dev != nullptr) {
        ggml_backend_dev_memory(dev, &free, &total);
    }
    return free;
}

size_t llama_vram_ledger::keep_margin_bytes() {
    static const size_t margin = [] {
        const char * e = getenv("LLAMA_ELASTIC_KV_MARGIN_MIB");
        const long mib = std::max<long>(32l, e && e[0] ? strtol(e, nullptr, 10) : 128l);
        return (size_t) mib << 20;
    }();
    return margin;
}

llama_vram_ledger::device_section * llama_vram_ledger::find_device(ggml_backend_dev_t dev) {
    for (auto & sec : devices) {
        if (dev != nullptr && sec.dev == dev) { return &sec; }
    }
    return nullptr;
}

const llama_vram_ledger::device_section * llama_vram_ledger::find_device(ggml_backend_dev_t dev) const {
    for (const auto & sec : devices) {
        if (dev != nullptr && sec.dev == dev) { return &sec; }
    }
    return nullptr;
}

void llama_vram_ledger::add_device(ggml_backend_dev_t dev) {
    if (dev != nullptr && find_device(dev) == nullptr) {
        devices.push_back({ dev, {} });
    }
}

uint64_t llama_vram_ledger::add_entry(llama_vram_entry entry) {
    if (entry.dev == nullptr) {
        return 0;
    }
    add_device(entry.dev);
    device_section * sec = find_device(entry.dev);
    const uint64_t id = next_id++;
    sec->entries.push_back({ id, std::move(entry) });
    std::stable_sort(sec->entries.begin(), sec->entries.end(),
            [](const item & a, const item & b) { return a.entry.priority < b.entry.priority; });
    return id;
}

void llama_vram_ledger::remove_entry(uint64_t id) {
    if (id == 0) {
        return;
    }
    for (auto & sec : devices) {
        auto it = std::find_if(sec.entries.begin(), sec.entries.end(),
                [id](const item & x) { return x.id == id; });
        if (it != sec.entries.end()) {
            sec.entries.erase(it);
            return;
        }
    }
}

size_t llama_vram_ledger::transient_peak_of(const device_section & sec, size_t * cur_out) const {
    size_t cur_sum = 0, peak_sum = 0;
    for (const auto & it : sec.entries) {
        if (it.entry.kind != LLAMA_VRAM_TRANSIENT) { continue; }
        const size_t c = it.entry.bytes       ? it.entry.bytes()       : 0;
        const size_t p = it.entry.floor_bytes ? it.entry.floor_bytes() : c;
        cur_sum  += c;
        peak_sum += std::max(c, p);
    }
    if (cur_out != nullptr) { *cur_out = cur_sum; }
    return peak_sum;
}

static size_t vram_sub_keep(size_t free, size_t keep_a, size_t keep_b) {
    return (free > keep_a && free - keep_a > keep_b) ? free - keep_a - keep_b : 0;
}

size_t llama_vram_ledger::free_for_borrow(ggml_backend_dev_t dev) const {
    const device_section * sec = find_device(dev);
    return vram_sub_keep(dev_free(dev), keep_margin_bytes(), sec ? transient_peak_of(*sec) : 0);
}

llama_vram_dev_stats llama_vram_ledger::stats(ggml_backend_dev_t dev) const {
    llama_vram_dev_stats st;
    st.dev = dev;
    if (dev != nullptr) {
        ggml_backend_dev_memory(dev, &st.dev_free, &st.dev_total);
    }
    if (const device_section * sec = find_device(dev)) {
        for (const auto & it : sec->entries) {
            const auto & e   = it.entry;
            const size_t cur = e.bytes       ? e.bytes()       : 0;
            const size_t flr = e.floor_bytes ? e.floor_bytes() : 0;
            if (e.kind == LLAMA_VRAM_KV_OWNER) {
                st.kv_mapped    += cur;
                st.kv_live_need += flr;
            } else if (e.kind == LLAMA_VRAM_BORROWER && cur > flr) {
                st.reclaimable_own += cur - flr;
            }
        }
        st.transient_peak = transient_peak_of(*sec, &st.transient_cur);
    }
    st.free_for_borrow = vram_sub_keep(st.dev_free, keep_margin_bytes(), st.transient_peak);
    return st;
}

void llama_vram_ledger::log_summary(const char * tag) const {
    for (const auto & sec : devices) {
        const llama_vram_dev_stats st = stats(sec.dev);
        const char * dev_name = sec.dev ? ggml_backend_dev_name(sec.dev) : "none";
        LLAMA_LOG_WARN("%s: [VRAM] %s dev=%s free=%.1f/%.1f MiB kv_mapped=%.1f MiB kv_live_need=%.1f MiB "
                "reclaimable_own=%.1f MiB transient_peak=%.1f MiB (cur=%.1f) free_for_borrow=%.1f MiB\n",
                __func__, tag ? tag : "status", dev_name,
                st.dev_free / 1048576.0, st.dev_total / 1048576.0,
                st.kv_mapped / 1048576.0, st.kv_live_need / 1048576.0,
                st.reclaimable_own / 1048576.0,
                st.transient_peak / 1048576.0, st.transient_cur / 1048576.0,
                st.free_for_borrow / 1048576.0);
    }
}

bool llama_vram_ledger::make_room(ggml_backend_dev_t dev, size_t bytes, const char * why, int max_priority) {
    if (bytes == 0) {
        return true;
    }
    device_section * sec = find_device(dev);
    if (sec == nullptr) {
        return false;
    }
    const int64_t t0_all    = ggml_time_us();
    const size_t  free0     = dev_free(dev);
    const size_t  want_free = bytes > SIZE_MAX - free0 ? SIZE_MAX : free0 + bytes;
    size_t        free_cur  = free0;
    std::string   steps_log;
    char          buf[128];

    for (const auto & it : sec->entries) {
        const auto & e = it.entry;
        if (e.kind != LLAMA_VRAM_BORROWER || e.priority > max_priority || !e.give_back) {
            continue;
        }
        if (free_cur >= want_free) {
            break;
        }
        const int64_t t_step = ggml_time_us();
        const size_t  freed  = e.give_back(want_free - free_cur);
        if (freed > 0) {
            std::snprintf(buf, sizeof(buf), "%s%s:%.1fMiB/%.1fms",
                    steps_log.empty() ? "" : ", ", e.name.c_str(), freed / 1048576.0, (ggml_time_us() - t_step) / 1000.0);
            steps_log += buf;
            free_cur = dev_free(dev);
        }
    }

    const bool ok = free_cur >= want_free;
    LLAMA_LOG_WARN("%s: [VRAM] make_room dev=%s ask=%.1f MiB why=%s steps=[%s] free=%.1f->%.1f MiB (%.1f ms) result=%s\n",
            __func__, dev ? ggml_backend_dev_name(dev) : "none", bytes / 1048576.0, why ? why : "-",
            steps_log.empty() ? "none" : steps_log.c_str(),
            free0 / 1048576.0, free_cur / 1048576.0, (ggml_time_us() - t0_all) / 1000.0, ok ? "ok" : "short");
    return ok;
}
