#pragma once
// [RTSWITCH] test-only runtime switches for A/B inside one server process.
// Normal runs: ggml_rs_get_int(name, def) is getenv(name) (read at every call; nothing else happens).
// The file mode is Linux only; elsewhere the function is plain getenv.
// If GGML_RUNTIME_SWITCH_FILE=<path> is set (debug), the file holds lines "NAME=<int>"; a value there overrides the
// environment and is re-read when the file's mtime changes (the file is stat'ed at most once per millisecond per
// shared library). A test flips a switch between two requests by rewriting the file while the server is idle.
// Callers that must not change in the middle of a forward pass sample the value once per graph eval themselves.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#if defined(__linux__)
#include <sys/stat.h>
#endif

#if defined(__linux__)
namespace ggml_rs_detail {
struct state {
    std::mutex                         m;
    const char *                       path = std::getenv("GGML_RUNTIME_SWITCH_FILE");
    std::map<std::string, long>        kv;
    long long                          mtime_ns = -1;
    std::atomic<int64_t>               last_stat_us{0};
};
inline state & st() { static state s; return s; }
inline void refresh(state & s) {
    const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now - s.last_stat_us.load(std::memory_order_relaxed) < 1000) { return; }
    s.last_stat_us.store(now, std::memory_order_relaxed);
    struct stat sb;
    if (stat(s.path, &sb) != 0) { return; }
    const long long mt = (long long) sb.st_mtim.tv_sec * 1000000000LL + sb.st_mtim.tv_nsec;
    std::lock_guard<std::mutex> lk(s.m);
    if (mt == s.mtime_ns) { return; }
    s.mtime_ns = mt;
    s.kv.clear();
    if (FILE * f = std::fopen(s.path, "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            char * eq = std::strchr(line, '=');
            if (eq == nullptr) { continue; }
            *eq = 0;
            char * k = line;
            while (*k == ' ' || *k == '\t') { ++k; }
            char * ke = k + std::strlen(k);
            while (ke > k && (ke[-1] == ' ' || ke[-1] == '\t')) { *--ke = 0; }
            s.kv[k] = std::strtol(eq + 1, nullptr, 10);
        }
        std::fclose(f);
    }
}
} // namespace ggml_rs_detail
#endif

inline long ggml_rs_get_int(const char * name, long def) {
#if defined(__linux__)
    auto & s = ggml_rs_detail::st();
    if (s.path != nullptr && s.path[0] != 0) {
        ggml_rs_detail::refresh(s);
        std::lock_guard<std::mutex> lk(s.m);
        auto it = s.kv.find(name);
        if (it != s.kv.end()) { return it->second; }
    }
#endif
    const char * e = std::getenv(name);
    return e != nullptr ? std::strtol(e, nullptr, 10) : def;
}
