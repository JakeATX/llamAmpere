#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  define AMP_API __declspec(dllexport)
#else
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#  define AMP_API __attribute__((visibility("default")))
#endif

namespace amp {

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

// Cross-platform atomic file replace (removes destination first on Windows where rename fails if dst exists).
inline bool atomic_replace_file(const std::filesystem::path & src, const std::filesystem::path & dst, std::string * err = nullptr) {
#if defined(_WIN32)
    if (MoveFileExW(src.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    if (err) *err = "MoveFileExW failed with error " + std::to_string(GetLastError());
    return false;
#else
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    if (err) *err = ec.message();
    return false;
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

// Fast structural fingerprint of a GGUF file (hashes file size + header/metadata bytes, not multi-10 GB payload).
inline bool fingerprint_gguf_header(const std::filesystem::path & path, std::array<uint8_t, 32> & out_sha256, uint64_t & out_file_size) {
    std::error_code ec;
    out_file_size = (uint64_t) std::filesystem::file_size(path, ec);
    if (ec || out_file_size < 24) return false;

    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    // Hash the first 4 MiB (covers full GGUF header + KV + tensor descriptors on every model) + total file size.
    const size_t cap = (size_t) std::min<uint64_t>(out_file_size, 4u * 1024u * 1024u);
    std::vector<uint8_t> buf(cap);
    f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) cap);
    if ((size_t) f.gcount() != cap) return false;

    Sha256 sha;
    sha.update_pod(out_file_size);
    sha.update(buf.data(), buf.size());
    out_sha256 = sha.finish();
    return true;
}

} // namespace amp
