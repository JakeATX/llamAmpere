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

size_t llama_vram_ledger::transient_peak(ggml_backend_dev_t dev, size_t * cur_out) const {
    if (cur_out != nullptr) { *cur_out = 0; }
    const device_section * sec = find_device(dev);
    return sec ? transient_peak_of(*sec, cur_out) : 0;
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

void llama_vram_ledger::log_summary(const char * tag, ggml_log_level level) const {
    for (const auto & sec : devices) {
        const llama_vram_dev_stats st = stats(sec.dev);
        const char * dev_name = sec.dev ? ggml_backend_dev_name(sec.dev) : "none";
        llama_log_internal(level, "%s: [VRAM] %s dev=%s free=%.1f/%.1f MiB kv_mapped=%.1f MiB kv_live_need=%.1f MiB "
                "reclaimable_own=%.1f MiB transient_peak=%.1f MiB (cur=%.1f) free_for_borrow=%.1f MiB\n",
                __func__, tag ? tag : "status", dev_name,
                st.dev_free / 1048576.0, st.dev_total / 1048576.0,
                st.kv_mapped / 1048576.0, st.kv_live_need / 1048576.0,
                st.reclaimable_own / 1048576.0,
                st.transient_peak / 1048576.0, st.transient_cur / 1048576.0,
                st.free_for_borrow / 1048576.0);
    }
}

std::vector<llama_vram_ledger::reclaimable_entry> llama_vram_ledger::reclaimable_borrowers(ggml_backend_dev_t dev, int max_priority) const {
    std::vector<reclaimable_entry> out;
    if (const device_section * sec = find_device(dev)) {
        for (const auto & it : sec->entries) {
            const auto & e = it.entry;
            if (e.kind != LLAMA_VRAM_BORROWER || e.priority > max_priority || !e.give_back) { continue; }
            const size_t cur = e.bytes ? e.bytes() : 0, flr = e.floor_bytes ? e.floor_bytes() : 0;
            if (cur > flr) { out.push_back({ e.name, cur - flr }); }
        }
    }
    return out;
}

bool llama_vram_ledger::make_room(ggml_backend_dev_t dev, size_t bytes, const char * why, int max_priority, bool allow_transient_trim) {
    if (bytes == 0) {
        return true;
    }
    device_section * sec = find_device(dev);
    if (sec == nullptr) {
        return false;
    }
    const int64_t t0_all    = ggml_time_us();
    const size_t  free0     = dev_free(dev);
    const char *  dev_name  = dev ? ggml_backend_dev_name(dev) : "none";
    size_t        free_cur  = free0;
    size_t        reported  = 0, progress = 0, logged_diff = 0;
    bool          allocator_holds = false;
    std::string   steps_log;
    char          buf[128];

    for (const auto & it : sec->entries) {
        const auto & e = it.entry;
        if (e.kind != LLAMA_VRAM_BORROWER || e.priority > max_priority || !e.give_back) {
            continue;
        }
        if (progress >= bytes) {
            break;
        }
        const int64_t t_step = ggml_time_us();
        const size_t  freed  = e.give_back(bytes - progress);
        free_cur = dev_free(dev);
        if (freed > 0) {
            reported = freed > SIZE_MAX - reported ? SIZE_MAX : reported + freed;
            std::snprintf(buf, sizeof(buf), "%s%s:%.1fMiB/%.1fms",
                    steps_log.empty() ? "" : ", ", e.name.c_str(), freed / 1048576.0, (ggml_time_us() - t_step) / 1000.0);
            steps_log += buf;
        }
        const size_t dev_gain = free_cur > free0 ? free_cur - free0 : 0;
        progress = std::max(dev_gain, reported);
        const size_t diff = reported > dev_gain ? reported - dev_gain : dev_gain - reported;
        if (diff > (size_t(64) << 20) && diff - (size_t(64) << 20) > logged_diff) {
            LLAMA_LOG_WARN("%s: [VRAM] make_room dev=%s step=%s: reported %.1f MiB vs device free +%.1f MiB (an allocator holds memory)\n",
                    __func__, dev_name, e.name.c_str(), reported / 1048576.0, dev_gain / 1048576.0);
            logged_diff = diff;
            if (reported > dev_gain) { allocator_holds = true; }
        } else if (diff < logged_diff) {
            logged_diff = diff;
        }
    }

    // fork (ELASTICMEM, DESIGN 7.11): paged MU pool only, evicting pass only (honours max_priority > PRIO_LOAN_MAX):
    // when reported > device gain ("an allocator holds memory"), trim TRANSIENT holders (graph reset before pool trim,
    // between graphs only) before the caller retries the map.
    size_t dev_gain = free_cur > free0 ? free_cur - free0 : 0;
    if (allow_transient_trim && max_priority > LLAMA_VRAM_PRIO_LOAN_MAX && allocator_holds && dev_gain < bytes) {
        const int64_t t_trim = ggml_time_us();
        const size_t  f_t0   = free_cur;
        bool          any_trimmed = false;
        for (const auto & it : sec->entries) {
            const auto & e = it.entry;
            if (e.kind != LLAMA_VRAM_TRANSIENT || e.priority > max_priority || !e.give_back) { continue; }
            if (dev_gain >= bytes) { break; }
            any_trimmed = true;
            const int64_t t_step = ggml_time_us();
            const size_t  freed  = e.give_back(bytes - dev_gain);
            free_cur = dev_free(dev);
            dev_gain = free_cur > free0 ? free_cur - free0 : 0;
            if (freed > 0) {
                std::snprintf(buf, sizeof(buf), "%s%s:%.1fMiB/%.1fms",
                        steps_log.empty() ? "" : ", ", e.name.c_str(), freed / 1048576.0, (ggml_time_us() - t_step) / 1000.0);
                steps_log += buf;
            }
        }
        if (any_trimmed) {
            progress = std::max(dev_gain, reported);
            LLAMA_LOG_WARN("%s: [VRAM] make_room dev=%s transient trim: free %.1f -> %.1f MiB (%.1f ms)\n",
                    __func__, dev_name, f_t0 / 1048576.0, free_cur / 1048576.0, (ggml_time_us() - t_trim) / 1000.0);
        }
    }

    const bool ok = progress >= bytes;
    LLAMA_LOG_WARN("%s: [VRAM] make_room dev=%s ask=%.1f MiB why=%s steps=[%s] progress=%.1f MiB free=%.1f->%.1f MiB (%.1f ms) result=%s\n",
            __func__, dev_name, bytes / 1048576.0, why ? why : "-",
            steps_log.empty() ? "none" : steps_log.c_str(),
            progress / 1048576.0, free0 / 1048576.0, free_cur / 1048576.0, (ggml_time_us() - t0_all) / 1000.0, ok ? "ok" : "short");
    return ok;
}
