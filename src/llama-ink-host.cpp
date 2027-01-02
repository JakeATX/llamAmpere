#include "llama-ink-host.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-arena.h"
#include "llama-moe-host-pin-plan.h"
#include "llama-moe-ram-tier.h"
#include "llama-numa-tp.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace {

int ink_host_env(const char * name, int def) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : def;
}

// the same test as the prompt streamer: a plain contiguous host weight in a non-repacked buffer
bool ink_host_weight(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr || t->view_src != nullptr || t->extra != nullptr ||
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) {
        return false;
    }
    const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    return !strstr(bname, "REPACK") && !strstr(bname, "AMX") && !strstr(bname, "KLEIDI") && !strstr(bname, "_Host");
}

bool ink_host_is_cuda_host(const ggml_tensor * t) {
    const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    return strstr(bname, "CUDA_Host") != nullptr;
}

// gate_up, gate, up, down: the streamer's order (includes B2 static 2-bucket hot/cold tensors when split)
std::vector<ggml_tensor *> ink_host_layer_experts_impl(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    if (layer.has_moe_bucket_split()) {
        for (int b = 0; b < layer.bucket_count(); ++b) {
            for (ggml_tensor * t : { layer.bucket_gate_up(b), layer.bucket_gate(b), layer.bucket_up(b), layer.bucket_down(b) }) {
                if (t != nullptr) {
                    res.push_back(t);
                }
            }
        }
        return res;
    }
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            if (ggml_type_is_fitq(t->type)) { // FITQ experts are not streamed or pinned, see llama-moe-cache.cpp
                return {};
            }
            res.push_back(t);
        }
    }
    return res;
}

struct ink_host_registry {
    std::mutex mtx;
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned; // [begin, end)
    std::unordered_map<const void *, std::pair<size_t, ggml_backend_buffer_type_t>> spans;
};

ink_host_registry & registry() {
    static ink_host_registry r;
    return r;
}

ggml_backend_reg_t ink_host_cuda_reg() {
    return ggml_backend_reg_by_name("CUDA");
}

#ifdef __linux__
// bytes of free 2 MiB (or larger) blocks, from /proc/buddyinfo
size_t ink_host_free_huge_bytes() {
    std::ifstream f("/proc/buddyinfo");
    std::string line;
    size_t blocks = 0;
    while (std::getline(f, line)) {
        const size_t zone = line.find("zone");
        if (zone == std::string::npos) {
            continue;
        }
        const char * c = line.c_str() + zone + 4;
        while (*c == ' ') { ++c; }
        while (*c && *c != ' ') { ++c; }
        for (int order = 0; *c; ++order) {
            char * end = nullptr;
            const unsigned long n = strtoul(c, &end, 10);
            if (end == c) {
                break;
            }
            c = end;
            if (order >= 9) {
                blocks += (size_t) n << (order - 9);
            }
        }
    }
    return blocks << 21;
}
#endif

// the experts' new home and its registrations; freed with the model
struct ink_host_state {
    void * arena = nullptr;
    size_t arena_size = 0;
    bool owns_arena = false; // the arena copy is ours; the direct buffer belongs to the model
    std::vector<void *> pins; // ggml_backend_cuda_host_pin(_ro), undone with ggml_backend_cuda_host_unpin
    std::vector<std::pair<uintptr_t, uintptr_t>> pinned_ranges;

    ~ink_host_state() {
        ggml_backend_reg_t reg = ink_host_cuda_reg();
        if (reg) {
            auto unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin");
            for (void * p : pins) { if (unpin) { unpin(p); } }
        }
        {
            auto & r = registry();
            std::lock_guard<std::mutex> lk(r.mtx);
            const uintptr_t lo = (uintptr_t) arena, hi = lo + arena_size;
            for (auto it = r.spans.begin(); it != r.spans.end();) {
                it = (uintptr_t) it->first >= lo && (uintptr_t) it->first < hi ? r.spans.erase(it) : std::next(it);
            }
            for (const auto & pr : pinned_ranges) {
                const auto it = std::find(r.pinned.begin(), r.pinned.end(), pr);
                if (it != r.pinned.end()) {
                    r.pinned.erase(it);
                }
            }
        }
#ifndef _WIN32
        if (owns_arena && arena) {
            munmap(arena, arena_size);
        }
#endif
    }
};

#ifdef __linux__
// kB value of a /proc/meminfo field, -1 if absent
long long pinhost_meminfo_kb(const char * key) {
    std::ifstream f("/proc/meminfo");
    std::string k;
    long long v = -1;
    std::string unit;
    while (f >> k >> v) {
        std::getline(f, unit);
        if (k == key) {
            return v;
        }
    }
    return -1;
}

// kB value of a /proc/self/status field, -1 if absent
long long pinhost_status_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    const size_t n = strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, n, key) == 0) {
            return atoll(line.c_str() + n);
        }
    }
    return -1;
}

// whether ptr sits in a file mapping (an mmap'd model) rather than anonymous memory (--load-mode none), /proc/self/maps
bool pinhost_file_backed(const void * ptr) {
    std::ifstream f("/proc/self/maps");
    std::string line;
    const uintptr_t a = (uintptr_t) ptr;
    while (std::getline(f, line)) {
        unsigned long lo = 0, hi = 0, inode = 0;
        char perms[8] = {}, dev[16] = {};
        unsigned long long off = 0;
        if (sscanf(line.c_str(), "%lx-%lx %7s %llx %15s %lu", &lo, &hi, perms, &off, dev, &inode) == 6 && a >= lo && a < hi) {
            return inode != 0;
        }
    }
    return false;
}
#endif

void ink_host_add_pinned(ink_host_state & st, uintptr_t lo, uintptr_t hi) {
    st.pinned_ranges.emplace_back(lo, hi);
    auto & r = registry();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.pinned.emplace_back(lo, hi);
}

#ifdef __linux__
void ink_host_apply_thp(void * ptr, size_t total, const char * tag) {
    const int thp = ink_host_env("LLAMA_INK_HOST_THP", 1);
    const size_t free_huge = ink_host_free_huge_bytes();
    if (thp > 0) {
        if (thp == 1 && free_huge < total / 2) {
            LLAMA_LOG_WARN("%s: [%s] no huge pages: %.1f GiB of free 2 MiB blocks for a %.1f GiB buffer "
                    "(LLAMA_INK_HOST_THP=2 asks anyway)\n", __func__, tag, free_huge / 1073741824.0, total / 1073741824.0);
#ifdef MADV_NOHUGEPAGE
            madvise(ptr, total, MADV_NOHUGEPAGE);
#endif
        } else if (madvise(ptr, total, MADV_HUGEPAGE) != 0) {
            LLAMA_LOG_WARN("%s: [%s] madvise(MADV_HUGEPAGE) failed: %s\n", __func__, tag, strerror(errno));
        }
    } else {
#ifdef MADV_NOHUGEPAGE
        madvise(ptr, total, MADV_NOHUGEPAGE);
#endif
    }
}
#endif

}

// Explicit low-level switches take precedence, including a value of 0.
bool llama_ink_host_has_overrides() {
    const auto set = [](const char * n) { const char * v = getenv(n); return v != nullptr && *v != '\0'; };
    return set("LLAMA_INK_HOST_ARENA") || set("LLAMA_INK_HOST_PIN");
}

llama_pinhost_mode llama_ink_host_mode() {
    const char * v = getenv("LLAMA_PINHOST");
    if (v == nullptr || *v == '\0' || strcmp(v, "0") == 0) {
        return llama_pinhost_mode::off;
    }
    if (strcmp(v, "1") == 0) {
        return llama_pinhost_mode::on;
    }
    if (strcmp(v, "auto") == 0) {
        return llama_pinhost_mode::automatic;
    }
    LLAMA_LOG_WARN("%s: [PINHOST] LLAMA_PINHOST=%s: expected 0, 1 or auto; off\n", __func__, v);
    return llama_pinhost_mode::off;
}

bool llama_ink_host_direct_enabled() {
    if (const char * v = getenv("LLAMA_PINHOST_DIRECT"); v != nullptr && *v != '\0') {
        return atoi(v) != 0;
    }
#ifdef _WIN32
    return true;
#else
    return false;
#endif
}

double llama_ink_host_headroom() {
    const char * hr = getenv("LLAMA_PINHOST_HEADROOM_MIB");
    if (hr && *hr) {
        return std::max(0.0, atof(hr)) * 1048576.0;
    }
#ifdef __linux__
    const double total = std::max(0LL, pinhost_meminfo_kb("MemTotal:")) * 1024.0;
#else
    const double total = (double) llama_moe_arena::total_memory();
#endif
    return std::max(4.0 * 1073741824.0, total * 0.10);
}

std::vector<ggml_tensor *> llama_ink_host_layer_experts(const llama_layer & layer) {
    return ink_host_layer_experts_impl(layer);
}

void llama_ink_host_layout_layer(const std::vector<ggml_tensor *> & experts, ggml_backend_buffer_type_t buft_dev,
        size_t align, llama_ink_host_layer_layout & out) {
    out = {};
    size_t off = 0;
    for (ggml_tensor * t : experts) {
        if (off > SIZE_MAX - align) {
            out = {};
            return;
        }
        off = GGML_PAD(off, align);
        out.offs.push_back(off);
        // Compact slot allocation even when host nb[2] is strided; pass a compact descriptor to get_alloc_size.
        ggml_tensor tmp = *t;
        tmp.nb[2] = (size_t) t->nb[1] * (size_t) t->ne[1];
        tmp.nb[3] = tmp.nb[2] * (size_t) t->ne[2];
        const size_t packed = (size_t) t->nb[1] * (size_t) t->ne[1] * (size_t) t->ne[2];
        const size_t device_alloc = buft_dev ? ggml_backend_buft_get_alloc_size(buft_dev, &tmp) : packed;
        if (device_alloc > SIZE_MAX - 512) {
            out = {};
            return;
        }
        const size_t alloc = std::max(packed, buft_dev ? device_alloc + 512 : packed);
        if (off > SIZE_MAX - alloc) {
            out = {};
            return;
        }
        out.tails.push_back(alloc - packed);
        off += alloc;
    }
    out.span = off;
}

size_t llama_ink_host_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (size_t) si.dwPageSize;
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t) page : 4096;
#endif
}

void * llama_ink_host_alloc(size_t size) {
    if (size == 0) {
        return nullptr;
    }
#ifdef _WIN32
    return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(__linux__)
    constexpr size_t huge = 2ull << 20;
    if (size <= SIZE_MAX - huge) {
        const size_t padded = size + huge;
        void * raw = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            return nullptr;
        }
        // 2 MiB aligned so Linux THP can back the direct buffer cleanly, matching LLAMA_INK_HOST_ARENA
        const uintptr_t start = (uintptr_t) raw;
        const uintptr_t aligned = (start + huge - 1) & ~(uintptr_t) (huge - 1);
        if (aligned > start) {
            munmap(raw, aligned - start);
        }
        const uintptr_t end = aligned + size;
        const uintptr_t raw_end = start + padded;
        if (raw_end > end) {
            munmap((void *) end, raw_end - end);
        }
        ink_host_apply_thp((void *) aligned, size, "PINHOST");
        return (void *) aligned;
    }
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return ptr == MAP_FAILED ? nullptr : ptr;
#else
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return ptr == MAP_FAILED ? nullptr : ptr;
#endif
}

void llama_ink_host_free(void * ptr, size_t size) {
    if (ptr == nullptr) {
        return;
    }
#ifdef _WIN32
    (void) size;
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, size);
#endif
}

bool llama_ink_host_pinned(const void * ptr, size_t size) {
    const uintptr_t lo = (uintptr_t) ptr;
    if (!ptr || !size || size > UINTPTR_MAX - lo) {
        return false;
    }
    const uintptr_t hi = lo + size;
    {
        auto & r = registry();
        std::lock_guard<std::mutex> lk(r.mtx);
        for (const auto & p : r.pinned) {
            if (lo >= p.first && hi <= p.second) {
                return true;
            }
        }
    }
    if (ggml_backend_reg_t reg = ink_host_cuda_reg()) {
        auto contains = (bool (*)(const void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin_contains");
        if (contains && contains(ptr, size)) {
            return true;
        }
    }
    return false;
}

size_t llama_ink_host_layer_span(const void * ptr, ggml_backend_buffer_type_t buft_dev) {
    auto & r = registry();
    std::lock_guard<std::mutex> lk(r.mtx);
    const auto it = r.spans.find(ptr);
    return it != r.spans.end() && it->second.second == buft_dev ? it->second.first : 0;
}

void llama_ink_host_prepare(const llama_model & model, ggml_backend_buffer_type_t buft_dev) {
    if (model.ink_host_pin() || model.hparams.n_expert == 0 || llama_moe_ram_tier_global() != nullptr) {
        return;
    }
    if (const auto * ink_buf = model.ink_host_buffer()) {
        if (!ink_buf->mem || ink_buf->pin_mode == llama_pinhost_mode::off) {
            return;
        }
        // The loader read the experts into their final host buffer. The model owns that RAM.
        auto state = std::make_shared<ink_host_state>();
        model.ink_host_pin_set(state);
        state->arena = ink_buf->mem.get();
        state->arena_size = ink_buf->size;
        state->owns_arena = false;
        const auto mode = ink_buf->pin_mode;
        if (mode == llama_pinhost_mode::automatic) {
            if (ink_buf->mlocked) {
                LLAMA_LOG_WARN("%s: [PINHOST] auto off: the model is mlocked; experts stay unpinned (LLAMA_PINHOST=1 forces)\n", __func__);
                return;
            }
            const size_t avail_ram = llama_moe_arena::available_memory();
            size_t ram_total = llama_moe_arena::total_memory();
            if (ram_total == 0) {
                ram_total = llama_moe_host_total_ram_bytes();
            }
#ifdef _WIN32
            constexpr bool is_windows = true;
#else
            constexpr bool is_windows = false;
#endif
            const auto fit = llama_ink_host_auto_fit(
                    ink_buf->size, avail_ram, ram_total, llama_ink_host_headroom(), /*check_avail_with_bytes=*/ false, is_windows);
            if (!fit.ok) {
                if (fit.wddm_capped) {
                    LLAMA_LOG_WARN("%s: [PINHOST] auto off (WDDM cap): %.2f GiB of host experts exceeds %.2f GiB "
                            "Windows WDDM pinned-RAM cap (%.1f GiB total RAM, free RAM %.1f GiB); experts stay in "
                            "unpinned anonymous RAM (LLAMA_PINHOST=1 forces, LLAMA_PINHOST=0 turns it off)\n", __func__,
                            ink_buf->size / 1073741824.0, fit.wddm_cap / 1073741824.0,
                            ram_total / 1073741824.0, avail_ram / 1073741824.0);
                } else {
                    LLAMA_LOG_WARN("%s: [PINHOST] auto off (post-load free RAM below headroom): %.2f GiB of host experts stay in "
                            "unpinned anonymous RAM (may swap), free RAM %.1f GiB, need %.1f GiB; LLAMA_PINHOST=0 turns it off\n", __func__,
                            ink_buf->size / 1073741824.0, avail_ram / 1073741824.0, fit.need_bytes / 1073741824.0);
                }
                return;
            }
        }
        ggml_backend_reg_t reg = ink_host_cuda_reg();
        auto pin = reg ? (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin") : nullptr;
        const int64_t t0 = ggml_time_us();
        if (pin && pin(state->arena, state->arena_size)) {
            state->pins.push_back(state->arena);
            ink_host_add_pinned(*state, (uintptr_t) state->arena, (uintptr_t) state->arena + state->arena_size);
            if (buft_dev) {
                auto & r = registry();
                std::lock_guard<std::mutex> lk(r.mtx);
                for (const auto & span : ink_buf->spans) {
                    r.spans[(char *) state->arena + span.first] = { span.second, buft_dev };
                }
            }
            LLAMA_LOG_WARN("%s: [PINHOST] %.2f GiB of host experts page-locked in their final direct buffer (%zu layers, pin %d) in %.0f ms\n",
                    __func__, ink_buf->size / 1073741824.0, ink_buf->spans.size(), static_cast<int>(mode),
                    (ggml_time_us() - t0) / 1000.0);
        } else {
            LLAMA_LOG_WARN("%s: [PINHOST] cannot page-lock the %.2f GiB direct expert buffer; experts stay in pageable anonymous RAM\n",
                    __func__, ink_buf->size / 1073741824.0);
        }
        return;
    }

    bool want_arena = ink_host_env("LLAMA_INK_HOST_ARENA", 0) != 0;
    bool want_pin   = ink_host_env("LLAMA_INK_HOST_PIN", 0) != 0;
    const auto pinhost = llama_ink_host_has_overrides() ? llama_pinhost_mode::off : llama_ink_host_mode();
    if (!want_arena && !want_pin && pinhost == llama_pinhost_mode::off) {
        if (const char * thp_env = getenv("LLAMA_INK_HOST_THP"); thp_env && *thp_env) {
            LLAMA_LOG_WARN("%s: [INKHOST] LLAMA_INK_HOST_THP=%s ignored: requires LLAMA_INK_HOST_ARENA=1\n", __func__, thp_env);
        }
        return;
    }
    if (!want_arena && pinhost == llama_pinhost_mode::off) { // PINHOST auto may still pick the arena below
        if (const char * thp_env = getenv("LLAMA_INK_HOST_THP"); thp_env && *thp_env) {
            LLAMA_LOG_WARN("%s: [INKHOST] LLAMA_INK_HOST_THP=%s ignored: requires LLAMA_INK_HOST_ARENA=1\n", __func__, thp_env);
        }
    }

    // the layers whose experts all sit in plain host weights; a looped layer's visits share tensors: once
    std::vector<std::vector<ggml_tensor *>> layers;
    std::vector<std::vector<ggml_tensor *>> arena_layers;
    for (const auto & layer : model.layers) {
        auto experts = ink_host_layer_experts_impl(layer);
        if (experts.empty() || !std::all_of(experts.begin(), experts.end(), ink_host_weight) ||
                std::find(layers.begin(), layers.end(), experts) != layers.end()) {
            continue;
        }
        // skip arena relocation for layers with a hot bank (moe_bank registers t->data) or CUDA_Host (already pinned)
        if (layer.ffn_exps_hot_map == nullptr &&
                std::none_of(experts.begin(), experts.end(), ink_host_is_cuda_host)) {
            arena_layers.push_back(experts);
        }
        layers.push_back(std::move(experts));
    }
    if (layers.empty()) {
        return;
    }
    bool in_place_ro = true;
    if (pinhost != llama_pinhost_mode::off) {
        // fork (PINHOST): page-lock the host experts so MoE cache misses and prompt streaming upload them by DMA instead
        // of the driver's staged pageable copies. An mmap'd model (file pages, which the driver will not register read
        // only) is first copied into an anonymous arena (LLAMA_INK_HOST_ARENA path), so mmap loading stays; anonymous
        // experts (--load-mode none) are pinned in place. auto: only when usable RAM (cgroup-aware) covers the pinned
        // bytes plus a headroom of max(4 GiB, 10% of RAM) (LLAMA_PINHOST_HEADROOM_MIB); LLAMA_PINHOST=0 is the kill switch.
        size_t bytes = 0;
        for (const auto & experts : layers) {
            for (const ggml_tensor * t : experts) {
                bytes += ggml_nbytes(t);
            }
        }
        const char * why = nullptr;
        bool file_backed = false;
        // pages someone already page-locked (another pin, a device-registered expert copy) are left alone
        if (ggml_backend_reg_t reg = ink_host_cuda_reg()) {
            auto unpinned = (bool (*)(const void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_is_unpinned");
            const ggml_tensor * t0 = layers.front().front();
            if (unpinned && !unpinned(t0->data, ggml_nbytes(t0))) {
                why = "the experts are already page-locked";
            }
        } else {
            why = "no CUDA backend";
        }
#ifdef __linux__
        std::vector<ggml_backend_buffer_t> seen_bufs;
        for (const auto & experts : layers) {
            for (const ggml_tensor * t : experts) {
                if (std::find(seen_bufs.begin(), seen_bufs.end(), t->buffer) == seen_bufs.end()) {
                    seen_bufs.push_back(t->buffer);
                    if (pinhost_file_backed(t->data)) {
                        file_backed = true;
                        break;
                    }
                }
            }
            if (file_backed) {
                break;
            }
        }
        // mlocked model pages (--load-mode mlock): the arena would leave a second locked copy
        if (!why && pinhost_status_kb("VmLck:") > 0) {
            why = "the model is mlocked";
        }
        const double headroom = llama_ink_host_headroom();
        // cgroup-aware free RAM (the MoE arena's probe). An arena is a new copy; anonymous experts pinned in place are
        // already resident, so only the headroom has to be free
        const double avail = (double) llama_moe_arena::available_memory();
        const double need  = (file_backed ? (double) bytes : 0.0) + headroom;
        if (!why && pinhost == llama_pinhost_mode::automatic && avail < need) {
            why = "not enough free RAM";
        }
        if (!why && llama_numa_tp() != nullptr) {
            why = "--numa tp keeps its own expert copies";
        }
        LLAMA_LOG_WARN("%s: [PINHOST] %s%s%s: %.2f GiB of host experts (%s), free RAM %.1f GiB, need %.1f GiB "
                "(%.1f GiB headroom); LLAMA_PINHOST=0 turns it off\n", __func__, why ? "off (" : "on", why ? why : "",
                why ? ")" : "", bytes/1073741824.0, file_backed ? "file pages -> anonymous arena" : "anonymous, pinned in place",
                avail/1073741824.0, need/1073741824.0, headroom/1073741824.0);
        in_place_ro = file_backed;
#else
        // no RAM probe and no arena off Linux: auto stays off, LLAMA_PINHOST=1 pins writable experts in place
        // (cudaHostRegisterReadOnly is Linux-only, so use writable registration here; mmap stays unpinned on failure)
        if (!why && pinhost == llama_pinhost_mode::automatic) {
            why = "auto needs Linux";
        }
        LLAMA_LOG_WARN("%s: [PINHOST] %s: %.2f GiB of host experts%s; LLAMA_PINHOST=0 turns it off\n", __func__,
                why ? "off" : "on (in place)", bytes/1073741824.0, why ? " (auto needs Linux; LLAMA_PINHOST=1 forces)" : "");
        in_place_ro = false;
#endif
        if (why != nullptr) {
            // decided once per model: a later context (drafter, second slot set) must not repoint live experts
            model.ink_host_pin_set(std::make_shared<ink_host_state>());
            return;
        }
        want_pin   = true;
        want_arena = file_backed;
    }
    auto state = std::make_shared<ink_host_state>();
    model.ink_host_pin_set(state);

    const size_t page = llama_ink_host_page_size();

    if (want_arena) {
        if (arena_layers.empty()) {
            LLAMA_LOG_WARN("%s: [INKHOST] LLAMA_INK_HOST_ARENA skipped: host experts are already CUDA_Host or use hot banks\n", __func__);
        } else {
#ifdef __linux__
            const size_t align = buft_dev ? std::max<size_t>(256, ggml_backend_buft_get_alignment(buft_dev)) : page;
            // layout: each layer at a page boundary, its tensors at the streamer's slot offsets, tails left zero
            struct place { ggml_tensor * t; size_t off; };
            std::vector<place> places;
            std::vector<std::pair<size_t, size_t>> layer_span; // offset of the layer, span
            size_t total = 0;
            for (const auto & experts : arena_layers) {
                total = GGML_PAD(total, page);
                const size_t base = total;
                size_t off = 0;
                for (ggml_tensor * t : experts) {
                    off = GGML_PAD(off, align);
                    places.push_back({ t, base + off });
                    off += buft_dev ? ggml_backend_buft_get_alloc_size(buft_dev, t) + 512 : ggml_nbytes(t);
                }
                layer_span.emplace_back(base, off);
                total = base + off;
            }
            total = GGML_PAD(total, page);

            constexpr size_t huge = 2ull << 20;
            const size_t padded = total + huge;
            void * raw = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED) {
                LLAMA_LOG_WARN("%s: [INKHOST] cannot map a %.2f GiB expert arena: %s; experts stay in file pages\n", __func__,
                        total/1073741824.0, strerror(errno));
            } else {
                // 2 MiB aligned, so the kernel can back it with huge pages
                const uintptr_t start = (uintptr_t) raw;
                const uintptr_t aligned = (start + huge - 1) & ~(uintptr_t) (huge - 1);
                if (aligned > start) {
                    munmap(raw, aligned - start);
                }
                const uintptr_t end = aligned + total, raw_end = start + padded;
                if (raw_end > end) {
                    munmap((void *) end, raw_end - end);
                }
                state->arena = (void *) aligned;
                state->arena_size = total;
                state->owns_arena = true;

                const int thp = ink_host_env("LLAMA_INK_HOST_THP", 1);
                const size_t free_huge = ink_host_free_huge_bytes();
                const char * thp_mode = "nohugepage";
                if (thp > 0) {
                    if (thp == 1 && free_huge < total/2) {
                        LLAMA_LOG_WARN("%s: [INKHOST] no huge pages: %.1f GiB of free 2 MiB blocks for a %.1f GiB arena "
                                "(LLAMA_INK_HOST_THP=2 asks anyway)\n", __func__, free_huge/1073741824.0, total/1073741824.0);
#ifdef MADV_NOHUGEPAGE
                        madvise(state->arena, total, MADV_NOHUGEPAGE);
#endif
                        thp_mode = "nohugepage-lowmem";
                    } else if (madvise(state->arena, total, MADV_HUGEPAGE) != 0) {
                        LLAMA_LOG_WARN("%s: [INKHOST] madvise(MADV_HUGEPAGE) failed: %s\n", __func__, strerror(errno));
                        thp_mode = "hugepage-failed";
                    } else {
                        thp_mode = "hugepage";
                    }
                } else {
#ifdef MADV_NOHUGEPAGE
                    madvise(state->arena, total, MADV_NOHUGEPAGE);
#endif
                }

                // copy in parallel (the first touch also faults the arena in), then point the tensors at their copy
                const int64_t t0 = ggml_time_us();
                const int n_thr = std::clamp(ink_host_env("LLAMA_INK_HOST_THREADS", 4), 1, 32);
                std::vector<std::thread> thr;
                for (int i = 0; i < n_thr; ++i) {
                    thr.emplace_back([&, i] {
                        for (size_t k = i; k < places.size(); k += n_thr) {
                            memcpy((char *) state->arena + places[k].off, places[k].t->data, ggml_nbytes(places[k].t));
                        }
                    });
                }
                for (auto & th : thr) {
                    th.join();
                }
                for (const place & p : places) {
                    void * old = p.t->data;
                    const size_t nb = ggml_nbytes(p.t);
                    p.t->data = (char *) state->arena + p.off;
                    // the file pages of the old copy are no longer read: drop them from this process (reclaimable cache)
                    const uintptr_t lo = ((uintptr_t) old + page - 1) & ~(uintptr_t) (page - 1);
                    const uintptr_t hi = ((uintptr_t) old + nb) & ~(uintptr_t) (page - 1);
                    if (hi > lo) {
                        madvise((void *) lo, hi - lo, MADV_DONTNEED);
                    }
                }
                if (buft_dev) {
                    auto & r = registry();
                    std::lock_guard<std::mutex> lk(r.mtx);
                    for (const auto & ls : layer_span) {
                        r.spans[(char *) state->arena + ls.first] = { ls.second, buft_dev };
                    }
                }
                LLAMA_LOG_WARN("%s: [INKHOST] %zu layers of host experts (%.2f GiB) copied to an anonymous arena in %.0f ms "
                        "(LLAMA_INK_HOST_ARENA, thp=%d %s free2M=%.1f GiB)\n", __func__, arena_layers.size(), total/1073741824.0,
                        (ggml_time_us() - t0)/1000.0, thp, thp_mode, free_huge/1073741824.0);
            }
#else
            GGML_UNUSED(buft_dev);
            LLAMA_LOG_WARN("%s: [INKHOST] LLAMA_INK_HOST_ARENA needs Linux; experts stay in file pages\n", __func__);
#endif
        }
    }

    if (want_pin) {
        ggml_backend_reg_t reg = ink_host_cuda_reg();
        const int64_t t0 = ggml_time_us();
        if (reg == nullptr) {
            LLAMA_LOG_WARN("%s: [INKHOST] LLAMA_INK_HOST_PIN: no CUDA backend\n", __func__);
        } else {
            const uintptr_t a_lo = (uintptr_t) state->arena, a_hi = a_lo + state->arena_size;
            if (state->arena) {
                auto pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin");
                if (pin && pin(state->arena, state->arena_size)) {
                    state->pins.push_back(state->arena);
                    ink_host_add_pinned(*state, a_lo, a_hi);
                }
            }
            // in place for any host experts not in the arena: CUDA_Host is already pinned; writable anonymous buffers use
            // host_pin (Linux and Windows), read-only file mappings host_pin_ro. Page-aligned ranges, merged so that no page is registered twice.
            auto pin_in_place = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg,
                    in_place_ro ? "ggml_backend_cuda_host_pin_ro" : "ggml_backend_cuda_host_pin");
            std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
            for (const auto & experts : layers) {
                for (const ggml_tensor * t : experts) {
                    const uintptr_t p_lo = (uintptr_t) t->data;
                    const uintptr_t p_hi = p_lo + ggml_nbytes(t);
                    if (state->arena && p_lo >= a_lo && p_hi <= a_hi) {
                        continue;
                    }
                    if (ink_host_is_cuda_host(t)) {
                        ink_host_add_pinned(*state, p_lo, p_hi);
                        continue;
                    }
                    const uintptr_t lo = p_lo & ~(uintptr_t) (page - 1);
                    const uintptr_t hi = (p_hi + page - 1) & ~(uintptr_t) (page - 1);
                    ranges.emplace_back(lo, hi);
                }
            }
            std::sort(ranges.begin(), ranges.end());
            std::vector<std::pair<uintptr_t, uintptr_t>> merged;
            for (const auto & r : ranges) {
                if (!merged.empty() && r.first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, r.second);
                } else {
                    merged.push_back(r);
                }
            }
            for (const auto & r : merged) {
                if (pin_in_place && pin_in_place((void *) r.first, r.second - r.first)) {
                    state->pins.push_back((void *) r.first);
                    ink_host_add_pinned(*state, r.first, r.second);
                }
            }
        }
        size_t n_pinned = 0;
        for (const auto & p : state->pinned_ranges) {
            n_pinned += p.second - p.first;
        }
        LLAMA_LOG_WARN("%s: [INKHOST] %.2f GiB of host experts page-locked (%s) in %.0f ms (LLAMA_INK_HOST_PIN)\n", __func__,
                n_pinned/1073741824.0, state->arena ? "arena" : in_place_ro ? "file pages in place" : "anonymous in place", (ggml_time_us() - t0)/1000.0);
    }
}
