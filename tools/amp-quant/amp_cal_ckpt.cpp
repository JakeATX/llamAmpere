#include "amp_cal_ckpt.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <thread>
#if !defined(_WIN32)
#  include <sys/stat.h>
#endif

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <sys/syscall.h>
#  endif
#endif
#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#endif

namespace amp {

namespace {

constexpr char     CK_MAGIC[8]   = { 'A', 'M', 'P', 'C', 'K', 'P', 'T', '1' };
constexpr char     CK_END[8]     = { 'A', 'M', 'P', 'C', 'E', 'N', 'D', '1' };
constexpr uint32_t CK_VERSION    = 2u;   // v2: header checksum, plan/ngl/exec-plan fields
constexpr uint64_t CK_PREAMBLE   = 8 + 4 + 4 + 8 + 8;   // magic, version, 0, blob_len, header checksum
constexpr uint64_t CK_TRAILER    = 8 + 8;
constexpr size_t   CK_IO_SLICE   = (size_t) 8 << 20;     // 8 MiB per fwrite/fread
constexpr uint64_t CK_SYNC_EVERY = (uint64_t) 256 << 20; // push dirty pages out and drop them from the page cache every 256 MiB

// Non-cryptographic 4-lane 64-bit hash over the byte stream (a few GB/s): catches truncation/bit rot, not an adversary.
class FastHash {
public:
    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        if (fill_ > 0) {
            const size_t take = std::min(len, (size_t) 32 - fill_);
            std::memcpy(buf_ + fill_, p, take);
            fill_ += take; p += take; len -= take;
            if (fill_ < 32) return;
            block(buf_);
            fill_ = 0;
        }
        while (len >= 32) { block(p); p += 32; len -= 32; }
        if (len) { std::memcpy(buf_, p, len); fill_ = len; }
    }
    uint64_t finish() {
        uint64_t h = total_ * 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < fill_; ++i) h = (h ^ buf_[i]) * 0x100000001B3ull;
        for (int i = 0; i < 4; ++i) { h ^= lane_[i]; h = (h << 29 | h >> 35) * 0xBF58476D1CE4E5B9ull; }
        h ^= h >> 31;
        return h;
    }
private:
    void block(const uint8_t * p) {
        uint64_t w[4];
        std::memcpy(w, p, 32);
        for (int i = 0; i < 4; ++i) {
            lane_[i] = (lane_[i] ^ w[i]) * 0x9E3779B97F4A7C15ull;
            lane_[i] ^= lane_[i] >> 32;
        }
        total_ += 32;
    }
    uint64_t lane_[4] = { 0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull };
    uint8_t  buf_[32] = {};
    size_t   fill_ = 0;
    uint64_t total_ = 0;
};

struct ByteW {
    std::string s;
    template <typename T> void pod(const T & v) { s.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
    void str(const std::string & v) { pod<uint64_t>(v.size()); s.append(v); }
    void arr32(const std::array<uint8_t, 32> & a) { s.append(reinterpret_cast<const char *>(a.data()), 32); }
    template <typename T> void vec(const std::vector<T> & v) { pod<uint64_t>(v.size()); if (!v.empty()) s.append(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T)); }
};

struct ByteR {
    const std::string & s;
    size_t off = 0;
    bool   ok = true;
    explicit ByteR(const std::string & b) : s(b) {}
    template <typename T> T pod() {
        T v{};
        if (!ok || off + sizeof(T) > s.size()) { ok = false; return v; }
        std::memcpy(&v, s.data() + off, sizeof(T)); off += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = pod<uint64_t>();
        if (!ok || n > s.size() - off) { ok = false; return {}; }
        std::string v = s.substr(off, (size_t) n); off += (size_t) n;
        return v;
    }
    void arr32(std::array<uint8_t, 32> & a) {
        if (!ok || off + 32 > s.size()) { ok = false; return; }
        std::memcpy(a.data(), s.data() + off, 32); off += 32;
    }
    template <typename T> void vec(std::vector<T> & v) {
        const uint64_t n = pod<uint64_t>();
        if (!ok || n > (s.size() - off) / sizeof(T)) { ok = false; return; }
        v.resize((size_t) n);
        if (n) std::memcpy(v.data(), s.data() + off, (size_t) n * sizeof(T));
        off += (size_t) n * sizeof(T);
    }
};

std::string serialize(const CkptHeader & h) {
    ByteW w;
    w.arr32(h.model_sha); w.arr32(h.ple_sha); w.arr32(h.corpus_sha);
    w.pod(h.model_size); w.pod(h.ple_size);
    w.str(h.cfg); w.str(h.arch); w.str(h.plan);
    w.pod(h.ngl); w.pod(h.short_ub); w.pod(h.short_ctx); w.pod(h.short_kv); w.pod(h.deep_ub); w.pod(h.deep_ctx); w.pod(h.deep_kv);
    w.pod(h.phase); w.pod(h.total_toks); w.pod(h.deep_toks); w.pod(h.chunks_done); w.pod(h.short_doc_idx); w.pod(h.short_repeated_toks);
    w.pod(h.deep_unique); w.pod(h.deep_repeated); w.pod(h.deep_next_seq); w.pod(h.max_depth); w.pod(h.elapsed_prev_sec);
    w.vec(h.short_doc_offs); w.vec(h.short_doc_fed);
    w.pod(h.unmatched_weight_ops); w.pod(h.gate_unmatched); w.pod(h.gate_nonfinite);
    w.pod<uint64_t>(h.groups.size());
    for (const auto & g : h.groups) {
        w.pod(g.gid); w.pod(g.kind); w.pod(g.K); w.pod(g.n_experts); w.str(g.rep_name); w.pod(g.shared_ntok);
        w.pod(g.n_triu); w.pod(g.n_diag); w.pod(g.n_counts); w.pod(g.n_etriu); w.pod(g.n_w); w.pod(g.n_w2);
    }
    w.pod<uint64_t>(h.gates.size());
    for (const auto & g : h.gates) { w.pod(g.layer); w.pod(g.n_expert); w.pod(g.events); }
    return w.s;
}

bool parse(const std::string & blob, CkptHeader & h) {
    ByteR r(blob);
    r.arr32(h.model_sha); r.arr32(h.ple_sha); r.arr32(h.corpus_sha);
    h.model_size = r.pod<uint64_t>(); h.ple_size = r.pod<uint64_t>();
    h.cfg = r.str(); h.arch = r.str(); h.plan = r.str();
    h.ngl = r.pod<int32_t>(); h.short_ub = r.pod<int32_t>(); h.short_ctx = r.pod<int32_t>(); h.short_kv = r.pod<int32_t>();
    h.deep_ub = r.pod<int32_t>(); h.deep_ctx = r.pod<int32_t>(); h.deep_kv = r.pod<int32_t>();
    h.phase = r.pod<uint32_t>(); h.total_toks = r.pod<uint64_t>(); h.deep_toks = r.pod<uint64_t>(); h.chunks_done = r.pod<uint64_t>();
    h.short_doc_idx = r.pod<uint64_t>(); h.short_repeated_toks = r.pod<uint64_t>();
    h.deep_unique = r.pod<uint64_t>(); h.deep_repeated = r.pod<uint64_t>(); h.deep_next_seq = r.pod<uint64_t>();
    h.max_depth = r.pod<int32_t>(); h.elapsed_prev_sec = r.pod<double>();
    r.vec(h.short_doc_offs); r.vec(h.short_doc_fed);
    h.unmatched_weight_ops = r.pod<uint64_t>(); h.gate_unmatched = r.pod<uint64_t>(); h.gate_nonfinite = r.pod<uint64_t>();
    const uint64_t ng = r.pod<uint64_t>();
    if (!r.ok || ng > (1ull << 20) || ng > (blob.size() - r.off) / 64u) return false;   // >= 64 bytes per group record: bounded by what is really there
    h.groups.resize((size_t) ng);
    for (auto & g : h.groups) {
        g.gid = r.pod<uint32_t>(); g.kind = r.pod<uint32_t>(); g.K = r.pod<int64_t>(); g.n_experts = r.pod<int64_t>();
        g.rep_name = r.str(); g.shared_ntok = r.pod<double>();
        g.n_triu = r.pod<uint64_t>(); g.n_diag = r.pod<uint64_t>(); g.n_counts = r.pod<uint64_t>();
        g.n_etriu = r.pod<uint64_t>(); g.n_w = r.pod<uint64_t>(); g.n_w2 = r.pod<uint64_t>();
    }
    for (const auto & g : h.groups) {
        if (!r.ok || g.kind > 5u || g.K < 0 || g.K > (1ll << 20) || g.n_experts < 1 || g.n_experts > (1ll << 16)) return false;
        const uint64_t lim = 1ull << 44;   // 16 TiB of doubles: anything bigger is a corrupt header, not a calibration
        if (g.n_triu > lim || g.n_diag > lim || g.n_counts > lim || g.n_etriu > lim || g.n_w > lim || g.n_w2 > lim) return false;
    }
    const uint64_t nt = r.pod<uint64_t>();
    if (!r.ok || nt > (1ull << 20) || nt > (blob.size() - r.off) / 20u) return false;
    h.gates.resize((size_t) nt);
    for (auto & g : h.gates) { g.layer = r.pod<int32_t>(); g.n_expert = r.pod<int64_t>(); g.events = r.pod<uint64_t>(); if (g.n_expert < 0 || g.n_expert > (1ll << 16)) return false; }
    return r.ok && r.off == blob.size();
}

// Push written pages to disk and drop them from the page cache, so a 40 GiB checkpoint does not evict the calibrator's working set.
// Returns false on any I/O error (a failed flush must fail the whole checkpoint: the previous generation is then left alone).
bool flush_range(FILE * f, uint64_t off, uint64_t len) {
    if (std::fflush(f) != 0 || std::ferror(f)) return false;
#if defined(__linux__)
    const int fd = fileno(f);
    if (fd >= 0) {
        const int rc = sync_file_range(fd, (off64_t) off, (off64_t) len, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
        if (rc != 0 && errno != EINVAL && errno != ENOSYS) return false;   // EINVAL/ENOSYS: filesystem has no range sync; the final fsync still decides
        (void) posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED);
    }
#else
    (void) off; (void) len;
#endif
    return true;
}

void drop_cache_read(FILE * f, uint64_t off, uint64_t len) {
#if defined(__linux__)
    const int fd = fileno(f);
    if (fd >= 0) (void) posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED);
#else
    (void) f; (void) off; (void) len;
#endif
}

} // namespace

uint64_t CkptHeader::payload_bytes() const {
    uint64_t n = 0;   // element counts are bounded by parse(); the sum saturates instead of wrapping
    const auto add = [&](uint64_t v) { n = (n > (1ull << 62) - v) ? (1ull << 62) : n + v; };
    // kind 5 keeps its row buffer (triu slot) and Gram (etriu slot) in fp32: 4 bytes per element there
    for (const auto & g : groups) add((g.n_diag + g.n_w + g.n_w2 + g.n_counts) * 8ull + (g.n_triu + g.n_etriu) * (g.kind == 5u ? 4ull : 8ull));
    for (const auto & g : gates) add((uint64_t) g.n_expert * 24ull);
    return n;
}

bool amp_rename_noreplace(const std::string & from, const std::string & to, int * err_no, bool * aliased) {
    if (aliased) *aliased = false;
    if (err_no) *err_no = 0;
#if defined(_WIN32)
    if (MoveFileExW(std::filesystem::path(from).wstring().c_str(), std::filesystem::path(to).wstring().c_str(), 0)) return true;
    if (err_no) {   // report errno values like the POSIX path so callers can test for EEXIST on every platform
        const DWORD le = GetLastError();
        *err_no = (le == ERROR_ALREADY_EXISTS || le == ERROR_FILE_EXISTS) ? EEXIST
                : (le == ERROR_FILE_NOT_FOUND || le == ERROR_PATH_NOT_FOUND) ? ENOENT
                : (le == ERROR_ACCESS_DENIED || le == ERROR_SHARING_VIOLATION) ? EACCES
                : EIO;
    }
    return false;
#else
#  if defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), 1u /* RENAME_NOREPLACE */) == 0) return true;
    if (errno != ENOSYS && errno != EINVAL) { if (err_no) *err_no = errno; return false; }   // EEXIST etc. are real answers; ENOSYS/EINVAL = not supported here
#  endif
    if (::link(from.c_str(), to.c_str()) != 0) { if (err_no) *err_no = errno; return false; }
    if (::unlink(from.c_str()) != 0) {   // `to` now exists and `from` is the SAME inode: report it, never pretend the move is clean
        if (err_no) *err_no = errno;
        if (aliased) *aliased = true;
        return false;
    }
    return true;
#endif
}

uint64_t ckpt_free_bytes(const std::string & path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::absolute(fs::path(path), ec).parent_path();
    if (ec || dir.empty()) dir = ".";
    const auto sp = fs::space(dir, ec);
    return ec ? 0ull : (uint64_t) sp.available;
}

// fsync the directory holding `path` so the rename itself is durable (POSIX only; a failure here is reported, the data is already safe).
static bool sync_parent_dir(const std::string & path) {
#if !defined(_WIN32)
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::absolute(fs::path(path), ec).parent_path();
    if (ec || dir.empty()) dir = ".";
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd < 0) return false;
    const bool ok = (::fsync(dfd) == 0);
    ::close(dfd);
    return ok;
#else
    (void) path;
    return true;
#endif
}

bool ckpt_write(const std::string & path, const CkptHeader & h, const std::vector<CkptSpan> & payload,
                double * secs, uint64_t * bytes_out, std::string * err, bool no_replace) {
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string tmp = path + ".tmp";
    auto fail = [&](const std::string & m, FILE * f) {
        if (f) std::fclose(f);
        std::error_code ec; fs::remove(tmp, ec);   // the previous checkpoint at `path` is never touched before the final rename
        if (err) *err = m;
        return false;
    };
    {   // never truncate an existing temp name: it may alias a published generation (a failed unlink after a hard link): unlink it, then create exclusively
        std::error_code ec0; fs::remove(tmp, ec0);
        if (ec0 || fs::exists(tmp, ec0)) return fail("cannot clear '" + tmp + "' before writing (" + ec0.message() + ")", nullptr);
    }
    FILE * f = std::fopen(tmp.c_str(), "wbx");
    if (!f) return fail("cannot create '" + tmp + "' exclusively", nullptr);

    const std::string blob = serialize(h);
    uint64_t total_payload = 0;
    for (const auto & s : payload) total_payload += s.bytes;
    if (total_payload != h.payload_bytes()) return fail("internal: checkpoint payload size does not match the header", f);

    FastHash hash;
    hash.update(blob.data(), blob.size());
    FastHash hhash;
    hhash.update(blob.data(), blob.size());
    const uint64_t hdr_hash = hhash.finish();
    const uint32_t ver = CK_VERSION, zero = 0;
    const uint64_t blob_len = blob.size();
    if (std::fwrite(CK_MAGIC, 1, 8, f) != 8 || std::fwrite(&ver, 4, 1, f) != 1 || std::fwrite(&zero, 4, 1, f) != 1 ||
        std::fwrite(&blob_len, 8, 1, f) != 1 || std::fwrite(&hdr_hash, 8, 1, f) != 1 || std::fwrite(blob.data(), 1, blob.size(), f) != blob.size()) {
        return fail("write failed (header) on '" + tmp + "'", f);
    }
    uint64_t pos = CK_PREAMBLE + blob.size(), synced = 0;
    if (const char * stall = std::getenv("AMP_CAL_TEST_CKPT_STALL_MS")) {   // test hook: hold a REPLACEMENT write open (tmp partial, previous generation in place) so a kill lands inside it
        std::error_code ec0;
        if (fs::exists(path, ec0)) { std::fflush(f); std::this_thread::sleep_for(std::chrono::milliseconds(std::atoll(stall))); }
    }
    for (const auto & s : payload) {
        const uint8_t * p = static_cast<const uint8_t *>(s.p);
        uint64_t left = s.bytes;
        while (left > 0) {
            const size_t n = (size_t) std::min<uint64_t>(left, CK_IO_SLICE);
            hash.update(p, n);
            if (std::fwrite(p, 1, n, f) != n) return fail("write failed (disk full?) on '" + tmp + "'", f);
            p += n; left -= n; pos += n;
            if (pos - synced >= CK_SYNC_EVERY) {
                if (!flush_range(f, synced, pos - synced)) return fail("flush/sync failed while writing '" + tmp + "'", f);
                synced = pos;
            }
        }
    }
    const uint64_t hv = hash.finish();
    if (std::fwrite(&hv, 8, 1, f) != 1 || std::fwrite(CK_END, 1, 8, f) != 8) return fail("write failed (trailer) on '" + tmp + "'", f);
    pos += CK_TRAILER;
    if (std::fflush(f) != 0 || std::ferror(f)) return fail("final flush failed on '" + tmp + "'", f);
#if !defined(_WIN32)
    if (fsync(fileno(f)) != 0) return fail("fsync failed on '" + tmp + "'", f);
#else
    if (_commit(_fileno(f)) != 0) return fail("commit failed on '" + tmp + "'", f);
#endif
    if (std::fclose(f) != 0) return fail("close failed on '" + tmp + "'", nullptr);
    {   // the file on disk must be exactly as long as what we wrote before it may replace the previous generation
        std::error_code ec;
        const uint64_t on_disk = (uint64_t) fs::file_size(tmp, ec);
        if (ec || on_disk != pos) return fail("'" + tmp + "' has " + std::to_string(on_disk) + " bytes on disk, expected " + std::to_string(pos), nullptr);
    }
    if (no_replace) {   // first generation: atomic publication that cannot overwrite anything that appeared in the meantime
        int en = 0; bool aliased = false;
        if (!amp_rename_noreplace(tmp, path, &en, &aliased)) {
            if (aliased) return fail("'" + path + "' was published but the temporary name could not be unlinked (errno " + std::to_string(en) + "); stopping so nothing can truncate it", nullptr);
            return fail(en == EEXIST ? "'" + path + "' appeared while the first checkpoint was being written; it is NOT overwritten (the new generation was discarded)"
                                     : "no-replace publication of '" + path + "' failed (errno " + std::to_string(en) + ")", nullptr);
        }
    } else {
        std::error_code ec;
        fs::rename(tmp, path, ec);
        if (ec) return fail("rename '" + tmp + "' -> '" + path + "' failed: " + ec.message(), nullptr);
    }
    if (!sync_parent_dir(path)) {   // the new generation is complete and in place; only its directory entry is not yet durable
        if (err) *err = "warning: directory sync failed after rename of '" + path + "'";
    }
    if (secs) *secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (bytes_out) *bytes_out = pos;
    return true;
}

bool CkptReader::open(const std::string & path, CkptHeader & h, std::string * err) {
    namespace fs = std::filesystem;
    close();
    auto fail = [&](const std::string & m) { close(); if (err) *err = m; return false; };
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open '" + path + "'");
    f_ = f; path_ = path;
#if !defined(_WIN32)
    struct stat st{};
    if (fstat(fileno(f), &st) != 0) return fail("cannot stat '" + path + "'");
    const uint64_t fsz = (uint64_t) st.st_size;   // size of THE OPEN inode, not of whatever the path points at now
#else
    std::error_code ec;
    const uint64_t fsz = (uint64_t) fs::file_size(path, ec);
    if (ec) return fail("cannot stat '" + path + "': " + ec.message());
#endif
    char magic[8]; uint32_t ver = 0, zero = 0; uint64_t blob_len = 0, hdr_hash = 0;
    if (fsz < CK_PREAMBLE + CK_TRAILER || std::fread(magic, 1, 8, f) != 8 || std::fread(&ver, 4, 1, f) != 1 ||
        std::fread(&zero, 4, 1, f) != 1 || std::fread(&blob_len, 8, 1, f) != 1 || std::fread(&hdr_hash, 8, 1, f) != 1) return fail("'" + path + "' is not a checkpoint (too short)");
    if (std::memcmp(magic, CK_MAGIC, 8) != 0) return fail("'" + path + "' is not an amp-cal checkpoint (bad magic)");
    if (ver != CK_VERSION) return fail("'" + path + "' has checkpoint version " + std::to_string(ver) + ", this build reads " + std::to_string(CK_VERSION));
    if (blob_len > fsz - CK_PREAMBLE - CK_TRAILER || blob_len > ((uint64_t) 1 << 28)) return fail("'" + path + "' is corrupt (header length)");
    std::string blob((size_t) blob_len, '\0');
    if (std::fread(blob.data(), 1, blob.size(), f) != blob.size()) return fail("'" + path + "' is truncated (header)");
    FastHash hh; hh.update(blob.data(), blob.size());
    if (hh.finish() != hdr_hash) return fail("'" + path + "' failed its header checksum (corrupt)");
    CkptHeader tmp;
    if (!parse(blob, tmp)) return fail("'" + path + "' is corrupt (header does not parse or holds out-of-range values)");
    const uint64_t expect = CK_PREAMBLE + blob_len + tmp.payload_bytes() + CK_TRAILER;
    if (expect != fsz) return fail("'" + path + "' is truncated or corrupt (" + std::to_string(fsz) + " bytes on disk, header says " + std::to_string(expect) + ")");
    h = std::move(tmp);
    blob_end_ = CK_PREAMBLE + blob_len;
    return true;
}

void CkptReader::close() {
    if (f_) { std::fclose(static_cast<FILE *>(f_)); f_ = nullptr; }
}

bool CkptReader::read_payload(const CkptHeader & h, const std::vector<CkptSpanMut> & payload, std::string * err) {
    FILE * f = static_cast<FILE *>(f_);
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (!f) return fail("checkpoint is not open");
    uint64_t total = 0;
    for (const auto & s : payload) total += s.bytes;
    if (total != h.payload_bytes()) return fail("internal: checkpoint payload spans do not match the header");
    // re-read the header region from the same handle so the integrity hash covers exactly the generation we parsed
#if defined(_WIN32)
    if (_fseeki64(f, (int64_t) CK_PREAMBLE, SEEK_SET) != 0) return fail("'" + path_ + "' seek failed");
#else
    if (fseeko(f, (off_t) CK_PREAMBLE, SEEK_SET) != 0) return fail("'" + path_ + "' seek failed");
#endif
    std::string blob((size_t) (blob_end_ - CK_PREAMBLE), '\0');
    if (std::fread(blob.data(), 1, blob.size(), f) != blob.size()) return fail("'" + path_ + "' is truncated (header)");
    FastHash hash;
    hash.update(blob.data(), blob.size());
    uint64_t pos = blob_end_, dropped = 0;
    for (const auto & s : payload) {
        uint8_t * p = static_cast<uint8_t *>(s.p);
        uint64_t left = s.bytes;
        while (left > 0) {
            const size_t n = (size_t) std::min<uint64_t>(left, CK_IO_SLICE);
            if (std::fread(p, 1, n, f) != n) return fail("'" + path_ + "' is truncated (payload)");
            hash.update(p, n);
            p += n; left -= n; pos += n;
            if (pos - dropped >= CK_SYNC_EVERY) { drop_cache_read(f, dropped, pos - dropped); dropped = pos; }
        }
    }
    uint64_t hv = 0; char endm[8];
    if (std::fread(&hv, 8, 1, f) != 1 || std::fread(endm, 1, 8, f) != 8 || std::memcmp(endm, CK_END, 8) != 0) return fail("'" + path_ + "' has no end marker (incomplete write)");
    if (hv != hash.finish()) return fail("'" + path_ + "' failed its integrity hash (corrupt)");
    return true;
}

bool ckpt_read_header(const std::string & path, CkptHeader & h, uint64_t * blob_end_off, std::string * err) {
    CkptReader r;
    if (!r.open(path, h, err)) return false;
    if (blob_end_off) *blob_end_off = 0;
    return true;
}

struct AmpAsyncCkptWriter::State {
    std::vector<uint8_t> staging;
    std::thread          worker;
    bool                 pending = false;
    AmpAsyncCkptResult   pending_res;
};

AmpAsyncCkptWriter::~AmpAsyncCkptWriter() {
    (void) flush(nullptr);
    delete state_;
    state_ = nullptr;
}

uint64_t AmpAsyncCkptWriter::avail_host_ram_bytes() {
#if defined(__linux__)
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 13, "%llu", &v) == 1) kb = (uint64_t) v;
            break;
        }
    }
    std::fclose(f);
    return kb * 1024ull;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (uint64_t) ms.ullAvailPhys;
    return 0;
#else
    return 0;
#endif
}

bool AmpAsyncCkptWriter::can_snapshot_async(uint64_t payload_bytes, uint64_t min_headroom_bytes) {
    if (const char * ev = std::getenv("AMP_CAL_ASYNC_CKPT")) {
        if (std::strcmp(ev, "0") == 0) return false;
    }
    if (payload_bytes == 0) return false;
    const uint64_t avail = avail_host_ram_bytes();
    if (avail == 0) return false;
    // Cap check avoids uint64_t overflow.
    if (payload_bytes > avail) return false;
    return (avail - payload_bytes) >= min_headroom_bytes;
}

bool AmpAsyncCkptWriter::has_pending() const {
    return state_ && state_->pending;
}

bool AmpAsyncCkptWriter::wait_pending(AmpAsyncCkptResult * out_prev) {
    if (!state_ || !state_->pending) return true;
    if (state_->worker.joinable()) state_->worker.join();
    state_->pending = false;
    if (out_prev) *out_prev = state_->pending_res;
    return state_->pending_res.ok;
}

bool AmpAsyncCkptWriter::flush(AmpAsyncCkptResult * out_prev) {
    const bool ok = wait_pending(out_prev);
    if (state_) {
        std::vector<uint8_t>().swap(state_->staging);
    }
    return ok;
}

bool AmpAsyncCkptWriter::submit(
        const std::string & path,
        const CkptHeader & h,
        const std::vector<CkptSpan> & payload,
        bool no_replace,
        bool allow_async,
        AmpAsyncCkptResult * out_prev,
        AmpAsyncCkptResult * out_sync,
        uint64_t min_headroom_bytes) {
    if (!state_) state_ = new State();
    // Always complete any previous background write before reusing the staging buffer.
    if (!wait_pending(out_prev)) {
        // Still allow caller to decide whether to continue; caller sees out_prev->ok == false.
    }

    const uint64_t total_b = h.payload_bytes();
    const bool already_sized = (state_->staging.capacity() >= total_b && total_b > 0);
    bool use_async = allow_async && total_b > 0;
    if (use_async) {
        if (const char * ev = std::getenv("AMP_CAL_ASYNC_CKPT")) {
            if (std::strcmp(ev, "0") == 0) use_async = false;
        }
    }
    if (use_async && !already_sized && !can_snapshot_async(total_b, min_headroom_bytes)) {
        use_async = false;
    }

    if (!use_async) {
        double secs = 0.0;
        uint64_t bytes = 0;
        std::string err;
        const bool ok = ckpt_write(path, h, payload, &secs, &bytes, &err, no_replace);
        if (out_sync) {
            out_sync->submitted_async = false;
            out_sync->ok              = ok;
            out_sync->copy_sec        = 0.0;
            out_sync->write_sec       = secs;
            out_sync->bytes           = bytes;
            out_sync->path            = path;
            out_sync->err             = err;
            out_sync->total_toks      = h.total_toks;
            out_sync->phase           = h.phase;
            out_sync->deep_next_seq   = h.deep_next_seq;
            out_sync->deep_ctx        = h.deep_ctx;
        }
        return ok;
    }

    const auto tc0 = std::chrono::steady_clock::now();
    try {
        if (state_->staging.size() < (size_t) total_b) {
            state_->staging.resize((size_t) total_b);
        }
    } catch (...) {
        // OOM during staging allocation -> fall back cleanly to synchronous direct write.
        double secs = 0.0;
        uint64_t bytes = 0;
        std::string err;
        const bool ok = ckpt_write(path, h, payload, &secs, &bytes, &err, no_replace);
        if (out_sync) {
            out_sync->submitted_async = false;
            out_sync->ok              = ok;
            out_sync->copy_sec        = 0.0;
            out_sync->write_sec       = secs;
            out_sync->bytes           = bytes;
            out_sync->path            = path;
            out_sync->err             = err;
            out_sync->total_toks      = h.total_toks;
            out_sync->phase           = h.phase;
            out_sync->deep_next_seq   = h.deep_next_seq;
            out_sync->deep_ctx        = h.deep_ctx;
        }
        return ok;
    }

    uint8_t * dst = state_->staging.data();
    size_t off = 0;
    for (const auto & s : payload) {
        if (s.bytes > 0 && s.p) {
            std::memcpy(dst + off, s.p, (size_t) s.bytes);
            off += (size_t) s.bytes;
        }
    }
    const double copy_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();

    std::vector<CkptSpan> staged_spans;
    staged_spans.push_back({ state_->staging.data(), (uint64_t) off });
    state_->pending = true;
    state_->pending_res = {};
    state_->pending_res.submitted_async = true;
    state_->pending_res.copy_sec        = copy_sec;
    state_->pending_res.path            = path;
    state_->pending_res.total_toks      = h.total_toks;
    state_->pending_res.phase           = h.phase;
    state_->pending_res.deep_next_seq   = h.deep_next_seq;
    state_->pending_res.deep_ctx        = h.deep_ctx;

    CkptHeader h_copy = h;
    State * st = state_;
    state_->worker = std::thread([st, path, h_copy = std::move(h_copy), staged_spans = std::move(staged_spans), no_replace]() mutable {
        double secs = 0.0;
        uint64_t bytes = 0;
        std::string err;
        const bool ok = ckpt_write(path, h_copy, staged_spans, &secs, &bytes, &err, no_replace);
        st->pending_res.ok        = ok;
        st->pending_res.write_sec = secs;
        st->pending_res.bytes     = bytes;
        st->pending_res.err       = std::move(err);
    });

    if (out_sync) {
        out_sync->submitted_async = true;
        out_sync->ok              = true;
        out_sync->copy_sec        = copy_sec;
        out_sync->write_sec       = 0.0;
        out_sync->bytes           = (uint64_t) off;
        out_sync->path            = path;
        out_sync->err.clear();
        out_sync->total_toks      = h.total_toks;
        out_sync->phase           = h.phase;
        out_sync->deep_next_seq   = h.deep_next_seq;
        out_sync->deep_ctx        = h.deep_ctx;
    }
    return true;
}

} // namespace amp
