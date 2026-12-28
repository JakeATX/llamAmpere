#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  if defined(__linux__)
#    include <sched.h>
#  endif
#  include <fcntl.h>
#  include <sys/file.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace amp {

// ---- dynamic CPU sizing : threads = PHYSICAL cores the process may actually run on, never SMT siblings, never a fixed guess. ----
struct AmpCpuInfo {
    int    logical_in_mask   = 0;   // logical CPUs in this process' affinity mask
    int    physical_in_mask  = 0;   // distinct physical cores among them
    int    physical_system   = 0;   // distinct physical cores on the machine (all online CPUs)
    double loadavg1          = -1;  // 1-minute load average (-1 unknown)
};

inline AmpCpuInfo amp_cpu_info() {
    AmpCpuInfo ci;
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    const int ncpu_probe = 4096;
    std::set<std::pair<long, long>> core_mask, core_all;
    auto core_of = [&](int cpu, std::pair<long, long> & out) {
        char path[160];
        long pkg = -1, core = -1;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        if (FILE * f = std::fopen(path, "r")) { if (std::fscanf(f, "%ld", &pkg) != 1) pkg = -1; std::fclose(f); }
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        if (FILE * f = std::fopen(path, "r")) { if (std::fscanf(f, "%ld", &core) != 1) core = -1; std::fclose(f); }
        if (core < 0) return false;
        out = { pkg, core };
        return true;
    };
    bool have_mask = (sched_getaffinity(0, sizeof(set), &set) == 0);
    for (int c = 0; c < ncpu_probe && c < CPU_SETSIZE; ++c) {
        std::pair<long, long> k;
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", c);
        if (!std::filesystem::exists(path)) { if (c > hw + 64) break; continue; }
        if (!core_of(c, k)) continue;
        core_all.insert(k);
        if (have_mask && CPU_ISSET(c, &set)) { core_mask.insert(k); ++ci.logical_in_mask; }
    }
    ci.physical_in_mask = (int) core_mask.size();
    ci.physical_system  = (int) core_all.size();
    if (FILE * f = std::fopen("/proc/loadavg", "r")) { double l = -1; if (std::fscanf(f, "%lf", &l) == 1) ci.loadavg1 = l; std::fclose(f); }
#endif
    if (ci.physical_in_mask <= 0) { ci.logical_in_mask = hw; ci.physical_in_mask = std::max(1, hw / 2); }
    if (ci.physical_system  <= 0) ci.physical_system = std::max(1, hw / 2);
    return ci;
}

// Path of the running executable (Windows GetModuleFileNameW, POSIX /proc/self/exe).
inline std::filesystem::path amp_self_executable_path(std::error_code & ec) {
    ec.clear();
#if defined(_WIN32)
    std::vector<wchar_t> buf(512);
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
        if (n == 0) {
            ec.assign((int) GetLastError(), std::system_category());
            return {};
        }
        if (n < buf.size() - 1) {
            return std::filesystem::path(std::wstring(buf.data(), n));
        }
        if (buf.size() >= 32768) {
            ec.assign(ERROR_BUFFER_OVERFLOW, std::system_category());
            return {};
        }
        buf.resize(buf.size() * 2);
    }
#else
    return std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
}

// Default worker-thread count: physical cores in the affinity mask. Prints what it chose and why (once per call site).
inline int amp_default_threads(const char * who) {
    const AmpCpuInfo ci = amp_cpu_info();
    std::printf("[%s] threads: %d (= physical cores in this process' CPU affinity mask; %d logical CPUs in the mask, %d physical cores on the machine, load avg %.1f)\n",
                who, ci.physical_in_mask, ci.logical_in_mask, ci.physical_system, ci.loadavg1);
    return ci.physical_in_mask;
}

// Checked unsigned integer multiplication (prevents size_t overflow in untrusted file parsers).
inline bool safe_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

// Minimal self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency; identical on Linux & Windows).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t len) {
        const auto * p = reinterpret_cast<const uint8_t *>(data);
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = p[i];
            if (buf_len_ == 64) {
                transform(buf_);
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void update_str(const std::string & s) {
        if (!s.empty()) update(s.data(), s.size());
    }

    template <typename T>
    void update_pod(const T & v) {
        update(&v, sizeof(T));
    }

    std::array<uint8_t, 32> finish() {
        uint64_t total_bits = bit_len_ + (uint64_t) buf_len_ * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0u;
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = (uint8_t) ((total_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf_);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((state_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = (uint8_t) ((state_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = (uint8_t) ((state_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = (uint8_t) (state_[i] & 0xFFu);
        }
        return out;
    }

    static std::string to_hex(const std::array<uint8_t, 32> & digest) {
        static const char hex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2 + 0] = hex[(digest[i] >> 4) & 0xFu];
            s[i * 2 + 1] = hex[digest[i] & 0xFu];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) |
                   ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8)  |
                   ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;

            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t bit_len_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

// Exact FNV-1a 64-bit hash.
inline uint64_t fnv1a_64_str(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= (uint64_t) c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Cross-platform bit-identical PRNG (splitmix64 + xoshiro256** + Box-Muller Gaussian).
// Eliminates libstdc++ vs MSVC std::normal_distribution divergence.
class PortableRng {
public:
    explicit PortableRng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s_[i] = z ^ (z >> 31);
        }
    }

    uint64_t next_u64() {
        const uint64_t r = rotl(s_[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return r;
    }

    double next_uniform01() {
        // Strictly in (0, 1) to keep log() finite in Box-Muller.
        return ((double) (next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // Advance the state exactly as n calls to next_normal_f32() would, without the Box-Muller math for the
    // pairs that are skipped whole: lets a caller snapshot the stream at row starts and draw rows in parallel.
    void skip_normals(uint64_t n) {
        if (n == 0) return;
        if (has_spare_) { has_spare_ = false; --n; }
        for (uint64_t i = 0; i < n / 2; ++i) { (void) next_u64(); (void) next_u64(); }
        if (n & 1) (void) next_normal_f32();
    }

    float next_normal_f32() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double u1 = next_uniform01();
        const double u2 = next_uniform01();
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        spare_     = (float) (r * std::sin(th));
        has_spare_ = true;
        return (float) (r * std::cos(th));
    }

private:
    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t s_[4]{};
    bool     has_spare_ = false;
    float    spare_     = 0.0f;
};

// Portable exclusive lockfile (Linux flock / Windows LockFileEx).
class FileLock {
public:
    FileLock() = default;
    ~FileLock() { unlock(); }

    FileLock(const FileLock &) = delete;
    FileLock & operator=(const FileLock &) = delete;

    bool try_lock(const std::filesystem::path & lock_path) {
        unlock();
        std::error_code ec;
        if (lock_path.has_parent_path()) {
            std::filesystem::create_directories(lock_path.parent_path(), ec);
        }
#if defined(_WIN32)
        HANDLE h = CreateFileW(
            lock_path.wstring().c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        OVERLAPPED ov{};
        if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
            CloseHandle(h);
            return false;
        }
        handle_ = h;
        return true;
#else
        int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd < 0) return false;
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            return false;
        }
        fd_ = fd;
        return true;
#endif
    }

    void unlock() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            UnlockFileEx(handle_, 0, 1, 0, &ov);
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// Process-unique temp filename preventing concurrent writer collisions.
inline std::filesystem::path make_unique_tmp_path(const std::filesystem::path & dst) {
    static std::atomic<uint64_t> counter{0};
    const uint64_t seq = ++counter;
#if defined(_WIN32)
    const uint64_t pid = (uint64_t) GetCurrentProcessId();
#else
    const uint64_t pid = (uint64_t) ::getpid();
#endif
    std::filesystem::path out = dst;
    out += ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    return out;
}

// Flush file contents to stable storage before atomic rename.
inline bool sync_file_to_disk(const std::filesystem::path & p) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(p.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    return ok != 0;
#else
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

// Cross-platform atomic file replace (syncs source file first; syncs parent dir on POSIX).
inline bool atomic_replace_file(const std::filesystem::path & src, const std::filesystem::path & dst, std::string * err = nullptr) {
    if (!sync_file_to_disk(src)) {   // an unsynced file must never replace (or outlive the recovery data of) the previous one
        if (err) *err = "could not sync '" + src.string() + "' to disk before the rename";
        return false;
    }
#if defined(_WIN32)
    if (MoveFileExW(src.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    if (err) *err = "MoveFileExW failed with error " + std::to_string(GetLastError());
    return false;
#else
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (ec) {
        if (err) *err = ec.message();
        return false;
    }
    {
        std::filesystem::path dir = dst.has_parent_path() ? dst.parent_path() : std::filesystem::path(".");
        const int dfd = ::open(dir.c_str(), O_RDONLY);
        bool dir_ok = false;
        if (dfd >= 0) {
            dir_ok = (::fsync(dfd) == 0 || errno == EINVAL || errno == ENOTSUP || errno == EROFS);
            ::close(dfd);
        }
        if (!dir_ok) {   // the file is in place but its directory entry may not survive a crash: report it, the caller keeps its recovery data
            if (err) *err = "'" + dst.string() + "' was renamed into place but syncing its directory failed";
            return false;
        }
    }
    return true;
#endif
}

// Query currently available host RAM in bytes, honoring Linux cgroup v2/v1 memory limits (0 if unavailable).
// cgroup memory headroom: limit minus usage, where reclaimable (inactive file) pages do not count as used.
// Never 0 when a limit exists (0 means "no cgroup limit" to the caller), so a full cgroup reports 1 byte.
inline uint64_t cg_headroom_bytes(uint64_t limit, uint64_t usage, uint64_t reclaimable) {
    const uint64_t used = (usage > reclaimable) ? usage - reclaimable : 0;
    return (limit > used) ? limit - used : 1ULL;
}

inline uint64_t get_available_host_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return (uint64_t) st.ullAvailPhys;
    }
    return 0;
#else
    uint64_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (f && std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) {
                    avail = (uint64_t) kb * 1024ULL;
                }
                break;
            }
        }
    }
    // The cgroup usage counter includes page cache. Inactive file pages are reclaimed before the limit bites, so they
    // count as free here (the usual "working set" = usage - inactive_file); without this, a box that has just written
    // or read a large file reports ~0 headroom and memory-gated work (calibration probes) is skipped for no reason.
    auto read_cg_reclaimable = [](const std::string & stat_path, const char * key) -> uint64_t {
        std::ifstream fs_(stat_path);
        std::string k; unsigned long long v = 0;
        while (fs_ >> k >> v) {
            if (k == key) return (uint64_t) v;
        }
        return 0;
    };
    auto read_cg_headroom = [&](const std::string & lim_path, const std::string & cur_path,
                                const std::string & stat_path, const char * stat_key) -> uint64_t {
        std::ifstream fl(lim_path), fc(cur_path);
        if (!fl || !fc) return 0;
        std::string ls, cs;
        if (!(fl >> ls) || ls == "max") return 0;
        if (!(fc >> cs)) return 0;
        char * e1 = nullptr; char * e2 = nullptr;
        const unsigned long long lim = std::strtoull(ls.c_str(), &e1, 10);
        const unsigned long long cur = std::strtoull(cs.c_str(), &e2, 10);
        if (!e1 || *e1 != '\0' || !e2 || *e2 != '\0' || lim == 0 || lim >= (1ULL << 60)) return 0;
        return cg_headroom_bytes(lim, cur, read_cg_reclaimable(stat_path, stat_key));
    };
    auto walk_cg_headroom = [&](const std::string & mount_root, const std::string & rel_path,
                                const char * lim_name, const char * cur_name, const char * stat_key) -> uint64_t {
        if (rel_path.find("..") != std::string::npos) return 0;
        std::string cur = rel_path;
        while (!cur.empty() && cur.back() == '/') cur.pop_back();
        if (!cur.empty() && cur.front() != '/') cur.insert(cur.begin(), '/');
        uint64_t best = 0;
        for (;;) {
            const std::string dir = mount_root + cur;
            const uint64_t h = read_cg_headroom(dir + "/" + lim_name, dir + "/" + cur_name, dir + "/memory.stat", stat_key);
            if (h > 0) best = (best == 0) ? h : std::min(best, h);
            if (cur.empty()) break;
            const size_t slash = cur.rfind('/');
            cur = (slash == std::string::npos || slash == 0) ? std::string() : cur.substr(0, slash);
        }
        return best;
    };
    std::string cg2_rel, cg1_rel;
    {
        std::ifstream fcg("/proc/self/cgroup");
        std::string line;
        while (fcg && std::getline(fcg, line)) {
            const size_t c1 = line.find(':');
            if (c1 == std::string::npos) continue;
            const size_t c2 = line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string id = line.substr(0, c1);
            const std::string ctrl = line.substr(c1 + 1, c2 - c1 - 1);
            const std::string path = line.substr(c2 + 1);
            if (id == "0" && ctrl.empty()) {
                cg2_rel = path;
            } else {
                size_t pos = 0;
                while (pos <= ctrl.size()) {
                    const size_t comma = ctrl.find(',', pos);
                    const std::string tok = (comma == std::string::npos) ? ctrl.substr(pos) : ctrl.substr(pos, comma - pos);
                    if (tok == "memory") { cg1_rel = path; break; }
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }
        }
    }
    const uint64_t cg2 = walk_cg_headroom("/sys/fs/cgroup", cg2_rel, "memory.max", "memory.current", "inactive_file");
    const uint64_t cg1 = (cg2 == 0) ? walk_cg_headroom("/sys/fs/cgroup/memory", cg1_rel, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file") : 0;
    const uint64_t cg = (cg2 > 0) ? cg2 : cg1;
    if (cg > 0) {
        avail = (avail > 0) ? std::min(avail, cg) : cg;
    }
    return avail;
#endif
}

inline std::string sanitize_tensor_filename(const std::string & name) {
    std::string out = name;
    for (char & c : out) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            c = '_';
        }
    }
    return out;
}

// Content-complete fingerprint of a GGUF model: SHA-256 over the byte size and EVERY byte of the file, and of every
// further part of a split GGUF (name-NNNNN-of-MMMMM.gguf), so two same-sized files that differ in any region, or a split source whose
// non-first part changed, never share an identity. (The old version hashed the size, the first 4 MiB and four 256 KiB samples.)
// The result is memoised per process on (path, size, mtime); the full read costs one pass over the file.
inline std::vector<std::filesystem::path> gguf_split_parts(const std::filesystem::path & path) {
    std::vector<std::filesystem::path> parts;
    const std::string fn = path.filename().string();
    const std::string tail_pat = "-of-";
    const size_t of = fn.rfind(tail_pat);
    const size_t ext = fn.rfind(".gguf");
    if (of == std::string::npos || ext == std::string::npos || of < 6 || ext != fn.size() - 5 || ext - (of + 4) != 5 || fn[of - 6] != '-') {
        parts.push_back(path);
        return parts;
    }
    const std::string total = fn.substr(of + 4, 5);
    const std::string stem  = fn.substr(0, of - 5);
    for (char c : total) if (c < '0' || c > '9') { parts.push_back(path); return parts; }
    const int n = std::atoi(total.c_str());
    if (n < 1) { parts.push_back(path); return parts; }
    for (int i = 1; i <= n; ++i) {
        char idx[16];
        std::snprintf(idx, sizeof(idx), "%05d", i);
        parts.push_back(path.parent_path() / (stem + idx + "-of-" + total + ".gguf"));
    }
    return parts;
}

inline bool fingerprint_gguf_header(const std::filesystem::path & path, std::array<uint8_t, 32> & out_sha256, uint64_t & out_file_size) {
    struct Memo { std::array<uint8_t, 32> sha; uint64_t sz; std::string mt; };
    static std::mutex mu;
    static std::map<std::string, Memo> memo;

    const std::vector<std::filesystem::path> parts = gguf_split_parts(path);
    std::error_code ec;
    uint64_t total = 0;
    for (const auto & pp : parts) {
        const uint64_t sz = (uint64_t) std::filesystem::file_size(pp, ec);
        if (ec) return false;
        total += sz;
    }
    out_file_size = total;
    if (parts.size() == 1 && total < 24) return false;
    std::string mt0; // every part's mtime: a change in a non-first part must miss the memo
    for (const auto & pp : parts) {
        const auto mt = std::filesystem::last_write_time(pp, ec);
        if (ec) return false;
        mt0 += std::to_string((long long) mt.time_since_epoch().count()) + ";";
    }
    const std::string key = path.string();
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = memo.find(key);
        if (it != memo.end() && it->second.sz == total && it->second.mt == mt0) { out_sha256 = it->second.sha; return true; }
    }

    Sha256 sha;
    sha.update_pod(total);
    std::vector<char> buf(1u << 20);
    for (const auto & pp : parts) {
        std::ifstream f(pp, std::ios::binary);
        if (!f) return false;
        // Calibration and shard workers must keep each GGUF basename. Renaming even a byte-identical copy changes this fingerprint.
        const std::string pn = pp.filename().string();
        sha.update_pod((uint64_t) pn.size());
        sha.update(pn.data(), pn.size());
        uint64_t psz = (uint64_t) std::filesystem::file_size(pp, ec);
        sha.update_pod(psz);
        uint64_t got_total = 0;
        while (f) {
            f.read(buf.data(), (std::streamsize) buf.size());
            const std::streamsize got = f.gcount();
            if (got > 0) { sha.update(buf.data(), (size_t) got); got_total += (uint64_t) got; }
        }
        if (!f.eof() || got_total != psz) return false;
    }
    out_sha256 = sha.finish();
    {
        std::lock_guard<std::mutex> lk(mu);
        memo[key] = Memo{ out_sha256, total, mt0 };
    }
    return true;
}

inline bool gguf_part_mtime_ns(const std::filesystem::path & p, int64_t & sec_out, int64_t & nsec_out) {
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return false;
#if defined(__APPLE__)
    sec_out  = (int64_t) st.st_mtimespec.tv_sec;
    nsec_out = (int64_t) st.st_mtimespec.tv_nsec;
#else
    sec_out  = (int64_t) st.st_mtim.tv_sec;
    nsec_out = (int64_t) st.st_mtim.tv_nsec;
#endif
    return true;
#else
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (ec) return false;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mt.time_since_epoch()).count();
    sec_out  = (int64_t) (ns / 1000000000LL);
    nsec_out = (int64_t) (ns % 1000000000LL);
    if (nsec_out < 0) { sec_out -= 1; nsec_out += 1000000000LL; }
    return true;
#endif
}

inline bool sha256_from_hex(const std::string & hex, std::array<uint8_t, 32> & out) {
    if (hex.size() != 64u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(hex[i * 2u]);
        const int lo = nib(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

// Opt-in cross-process (basename, file_size, mtime_ns) -> sha256 memo cache for GGUF fingerprints.
// Every split part's basename, byte size, and nanosecond mtime are part of the cache key so any rename,
// resize, or modification invalidates the entry. Cache I/O errors are non-fatal (falls back to direct hashing).
inline bool fingerprint_gguf_header_cached(
        const std::filesystem::path & path,
        const std::filesystem::path & cache_path,
        std::array<uint8_t, 32> & out_sha256,
        uint64_t & out_file_size,
        bool * out_cache_hit = nullptr,
        std::string * warn_out = nullptr) {
    if (out_cache_hit) *out_cache_hit = false;
    if (warn_out) warn_out->clear();
    if (cache_path.empty()) {
        return fingerprint_gguf_header(path, out_sha256, out_file_size);
    }

    const std::vector<std::filesystem::path> parts = gguf_split_parts(path);
    std::error_code ec;
    uint64_t total = 0;
    std::string key = "v1|" + std::to_string(parts.size()) + "|";
    std::string parts_sig;
    bool cacheable = true;
    for (const auto & pp : parts) {
        const uint64_t sz = (uint64_t) std::filesystem::file_size(pp, ec);
        if (ec) return false;
        int64_t m_sec = 0, m_nsec = 0;
        if (!gguf_part_mtime_ns(pp, m_sec, m_nsec)) return false;
        const std::string base = pp.filename().string();
        for (char c : base) {
            if (c == '\t' || c == '\n' || c == '\r') { cacheable = false; break; }
        }
        total += sz;
        parts_sig += std::to_string(base.size()) + ":" + base + ":" +
                     std::to_string((unsigned long long) sz) + ":" +
                     std::to_string((long long) m_sec) + ":" +
                     std::to_string((long long) m_nsec) + ";";
    }
    if (parts.size() == 1 && total < 24) return false;
    if (!cacheable) {
        return fingerprint_gguf_header(path, out_sha256, out_file_size);
    }
    key += std::to_string((unsigned long long) total) + "|" + parts_sig;

    auto read_cache = [&](std::vector<std::pair<std::string, std::string>> & entries,
                          std::array<uint8_t, 32> * found_sha) -> bool {
        entries.clear();
        std::ifstream cf(cache_path);
        if (!cf) return false;
        std::string line;
        bool hit = false;
        while (std::getline(cf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.rfind('\t');
            if (tab == std::string::npos || tab == 0) continue;
            const std::string k = line.substr(0, tab);
            const std::string h = line.substr(tab + 1);
            std::array<uint8_t, 32> tmp_sha{};
            if (!sha256_from_hex(h, tmp_sha)) continue;
            if (found_sha && k == key) {
                *found_sha = tmp_sha;
                hit = true;
            }
            entries.emplace_back(k, h);
        }
        return hit;
    };

    {
        std::vector<std::pair<std::string, std::string>> ignored;
        std::array<uint8_t, 32> cached_sha{};
        if (read_cache(ignored, &cached_sha)) {
            out_sha256    = cached_sha;
            out_file_size = total;
            if (out_cache_hit) *out_cache_hit = true;
            return true;
        }
    }

    if (!fingerprint_gguf_header(path, out_sha256, out_file_size)) return false;

    const std::string new_hex = Sha256::to_hex(out_sha256);
    FileLock lock;
    const std::filesystem::path lock_path = std::filesystem::path(cache_path.string() + ".lock");
    bool locked = false;
    for (int attempt = 0; attempt < 50; ++attempt) {
        if (lock.try_lock(lock_path)) { locked = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!locked) {
        if (warn_out) *warn_out = "AMP_GGUF_FP_CACHE lock busy for '" + cache_path.string() + "'; skipped cache update";
        return true;
    }

    std::vector<std::pair<std::string, std::string>> entries;
    read_cache(entries, nullptr);
    std::vector<std::pair<std::string, std::string>> updated;
    updated.reserve(entries.size() + 1u);
    for (const auto & kv : entries) {
        if (kv.first != key) updated.push_back(kv);
    }
    updated.emplace_back(key, new_hex);
    static constexpr size_t kMaxCacheEntries = 1024u;
    if (updated.size() > kMaxCacheEntries) {
        updated.erase(updated.begin(), updated.begin() + (std::ptrdiff_t) (updated.size() - kMaxCacheEntries));
    }

    const std::filesystem::path tmp = make_unique_tmp_path(cache_path);
    if (cache_path.has_parent_path()) {
        std::filesystem::create_directories(cache_path.parent_path(), ec);
    }
    std::ofstream of(tmp, std::ios::binary | std::ios::trunc);
    if (!of) {
        if (warn_out) *warn_out = "AMP_GGUF_FP_CACHE cannot write '" + tmp.string() + "'";
        return true;
    }
    for (const auto & kv : updated) {
        of << kv.first << '\t' << kv.second << '\n';
    }
    of.flush();
    of.close();
    std::string rerr;
    if (!of || !atomic_replace_file(tmp, cache_path, &rerr)) {
        std::filesystem::remove(tmp, ec);
        if (warn_out) *warn_out = "AMP_GGUF_FP_CACHE publish failed for '" + cache_path.string() + "'" + (rerr.empty() ? "" : (": " + rerr));
    }
    return true;
}

// Streaming full-file SHA-256 + byte size (for cache keys bound to external calibration text files).
inline bool fingerprint_file_sha256(const std::filesystem::path & path, std::array<uint8_t, 32> & out_sha256, uint64_t & out_file_size) {
    std::error_code ec;
    out_file_size = (uint64_t) std::filesystem::file_size(path, ec);
    if (ec) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    Sha256 sha;
    sha.update_pod(out_file_size);
    std::vector<char> buf(65536u);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        const std::streamsize got = f.gcount();
        if (got > 0) sha.update(buf.data(), (size_t) got);
    }
    if (!f.eof() && f.fail()) return false;
    out_sha256 = sha.finish();
    return true;
}

// Compute combined source identity for base model (full streaming GGUF fingerprint) + optional external --ple
// (full streaming SHA-256 + byte size so small middle edits in --ple can never hit stale caches).
inline bool compute_model_source_fingerprint(
        const std::filesystem::path & model_path,
        const std::filesystem::path & ple_path,
        std::array<uint8_t, 32> & out_model_sha,
        uint64_t & out_model_sz,
        std::array<uint8_t, 32> & out_ple_sha,
        uint64_t & out_ple_sz) {
    out_ple_sha.fill(0u);
    out_ple_sz = 0;
    if (!fingerprint_gguf_header(model_path, out_model_sha, out_model_sz)) return false;
    if (!ple_path.empty()) {
        if (!fingerprint_file_sha256(ple_path, out_ple_sha, out_ple_sz)) return false;
    }
    return true;
}

} // namespace amp
