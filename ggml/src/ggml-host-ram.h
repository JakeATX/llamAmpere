#pragma once

// The host RAM this process may use: the smaller of /proc/meminfo and the memory limit of its cgroup (a container, a systemd
// unit), which /proc/meminfo does not show. The one reader behind every RAM gate, in ggml and in llama.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

struct ggml_host_ram_view {
    uint64_t meminfo   = 0;          // MemAvailable
    uint64_t cgroup    = UINT64_MAX; // tightest group headroom; UINT64_MAX = no limit found
    uint64_t available = 0;          // min of the two
    std::string group;               // the group directory that binds, when one does
    uint64_t memtotal  = 0;          // MemTotal (0 when not found)
    uint64_t limit     = UINT64_MAX; // tightest min(memory.max, memory.high) on the path; UINT64_MAX = none
    uint64_t total     = 0;          // min(memtotal, limit): host RAM this process may use; 0 when unknown
};

// The "<key> <number>" lines of a meminfo / memory.stat style file, in one pass: out[i] is set for each key found.
// Returns how many keys were found.
inline int ggml_host_ram_file_keys(const std::string & path, const char * const * keys, uint64_t * out, int n_keys) {
    std::ifstream input(path);
    std::string line;
    int found = 0;
    while (found < n_keys && std::getline(input, line)) {
        for (int i = 0; i < n_keys; ++i) {
            const size_t n = strlen(keys[i]);
            if (line.compare(0, n, keys[i]) == 0 && line.size() > n && (line[n] == ' ' || line[n] == '\t')) {
                char * end = nullptr;
                const char * p = line.c_str() + n;
                const unsigned long long v = strtoull(p, &end, 10);
                if (end != p) { out[i] = v; ++found; }
                break;
            }
        }
    }
    return found;
}

// A single-number cgroup file. "max" (no limit) and a missing file both give false.
inline bool ggml_host_ram_file_value(const std::string & path, uint64_t & out) {
    std::ifstream input(path);
    std::string word;
    if (!(input >> word) || word.empty() || word[0] < '0' || word[0] > '9') { return false; }
    out = strtoull(word.c_str(), nullptr, 10);
    return true;
}

// The limits of one cgroup hierarchy, from our group up to the root: a parent limit binds its children, and MemAvailable
// sees none of them. v1 is the memory controller of the old layout, with other file names and "no limit" as a huge number.
inline void ggml_host_ram_groups(ggml_host_ram_view & view, const std::string & root, std::string rel, bool v1) {
    while (!rel.empty() && rel[0] == '/') {
        const std::string dir = root + (rel == "/" ? "" : rel);
        uint64_t limit = UINT64_MAX, high = 0, current = 0;
        if (v1) {
            if (ggml_host_ram_file_value(dir + "/memory.limit_in_bytes", limit) && limit >= (1ull << 60)) { limit = UINT64_MAX; }
        } else {
            ggml_host_ram_file_value(dir + "/memory.max", limit); // "max" or no file leaves UINT64_MAX
            if (ggml_host_ram_file_value(dir + "/memory.high", high) && high < limit) { limit = high; }
        }
        if (limit < view.limit) { view.limit = limit; } // RAMSAFE: caps total_memory(); does not touch available
        if (limit != UINT64_MAX && ggml_host_ram_file_value(dir + (v1 ? "/memory.usage_in_bytes" : "/memory.current"), current)) {
            // The group's file LRU (active + inactive) is page cache the kernel reclaims at the limit, as MemAvailable
            // assumes system-wide. shmem sits on the anon LRU and mlocked pages on unevictable, so both stay counted as
            // used. In v1 the plain keys leave out the child groups, which the usage contains: take the total_ ones.
            static const char * const stat_v2[] = { "inactive_file", "active_file" };
            static const char * const stat_v1[] = { "total_inactive_file", "total_active_file" };
            uint64_t file[2] = { 0, 0 };
            ggml_host_ram_file_keys(dir + "/memory.stat", v1 ? stat_v1 : stat_v2, file, 2);
            const uint64_t cache = file[0] + file[1];
            const uint64_t used = current > cache ? current - cache : 0;
            const uint64_t room = limit > used ? limit - used : 0;
            if (room < view.cgroup) { view.cgroup = room; view.group = dir; }
        }
        if (rel == "/") { break; }
        const size_t cut = rel.find_last_of('/');
        rel = cut == 0 ? "/" : rel.substr(0, cut);
    }
}

inline ggml_host_ram_view ggml_host_ram_read(const std::string & meminfo_path,
        const std::string & cgroup_root, const std::string & cgroup_rel, const std::string & cgroup_v1_rel) {
    ggml_host_ram_view view;
    static const char * const mem_keys[] = { "MemAvailable:", "MemTotal:" };
    uint64_t kib[2] = { UINT64_MAX, UINT64_MAX }; // UINT64_MAX = not found
    ggml_host_ram_file_keys(meminfo_path, mem_keys, kib, 2);
    if (kib[0] == UINT64_MAX || kib[0] > UINT64_MAX / 1024) { return view; }
    view.meminfo = kib[0] * 1024;
    view.memtotal = kib[1] <= UINT64_MAX / 1024 ? kib[1] * 1024 : 0;
    ggml_host_ram_groups(view, cgroup_root, cgroup_rel, false);
    ggml_host_ram_groups(view, cgroup_root + "/memory", cgroup_v1_rel, true);
    view.available = std::min(view.meminfo, view.cgroup);
    view.total = std::min(view.memtotal, view.limit);
    if (view.cgroup >= view.meminfo) { view.group.clear(); }
    return view;
}

// the group paths in the text of /proc/self/cgroup ("" = none)
inline void ggml_host_ram_parse_groups(const std::string & text, std::string & v2, std::string & v1) {
    v2.clear();
    v1.clear();
    size_t at = 0;
    while (at < text.size()) {
        const size_t end = std::min(text.find('\n', at), text.size());
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        // "<id>:<controllers>:<path>"; v2 has id 0 and no controllers, v1 lists them with commas
        const size_t c1 = line.find(':');
        const size_t c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
        if (c2 == std::string::npos) { continue; }
        std::string path = line.substr(c2 + 1);
        const std::string deleted = " (deleted)";
        if (path.size() > deleted.size() && path.compare(path.size() - deleted.size(), deleted.size(), deleted) == 0) {
            path.resize(path.size() - deleted.size());
        }
        if (line.compare(0, 3, "0::") == 0) {
            v2 = path;
        } else if (("," + line.substr(c1 + 1, c2 - c1 - 1) + ",").find(",memory,") != std::string::npos) {
            v1 = path;
        }
    }
}

#ifdef __linux__
// The group path cannot change under us without a restart of the unit: read it once. A path that is gone or not
// under /sys/fs/cgroup (no cgroup namespace in a container) has no limit files, which reads as no limit: today's
// behavior.
struct ggml_host_ram_paths {
    std::string v2; // the "0::" line
    std::string v1; // the line of the v1 memory controller; a mixed layout has both
};

inline const ggml_host_ram_paths & ggml_host_ram_own_groups() {
    static const ggml_host_ram_paths paths = [] {
        ggml_host_ram_paths out;
        const char * source = getenv("LLAMA_RAM_AVAIL_SOURCE");
        if (source && strcmp(source, "meminfo") == 0) { return out; }
        std::ifstream input("/proc/self/cgroup");
        std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        ggml_host_ram_parse_groups(text, out.v2, out.v1);
        return out;
    }();
    return paths;
}

inline ggml_host_ram_view ggml_host_ram_now() {
    const auto & paths = ggml_host_ram_own_groups();
    return ggml_host_ram_read("/proc/meminfo", "/sys/fs/cgroup", paths.v2, paths.v1);
}

// Usable RAM in bytes: 0 when unknown, 1 when a limit is reached (known, and nothing is left).
inline size_t ggml_host_ram_available() {
    const ggml_host_ram_view view = ggml_host_ram_now();
    if (view.meminfo > 0 && view.available == 0) { return 1; }
    return view.available > SIZE_MAX ? SIZE_MAX : (size_t) view.available;
}
#endif
