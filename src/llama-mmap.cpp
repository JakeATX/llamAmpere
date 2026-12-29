#include "llama-mmap.h"

#include "llama-impl.h"
#include "llama-ple-prefetch.h"
#include "llama-moe-arena.h"

#include "ggml.h"

#include <cstring>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <cerrno>
#include <algorithm>
#include <atomic>
#include <thread>
#include <utility>
#include <vector>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <malloc.h>
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#ifdef _WIN32
#    define llama_mmap_ftell _ftelli64
#    define llama_mmap_fseek _fseeki64
#else
#    define llama_mmap_ftell ftello
#    define llama_mmap_fseek fseeko
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

// llama_file

struct llama_file::impl {
#if defined(_WIN32)
    // Keep the buffered handle as the logical cursor; the direct handle only issues aligned I/O.
    HANDLE fp_win32        = INVALID_HANDLE_VALUE;
    HANDLE fp_win32_direct = INVALID_HANDLE_VALUE;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        while (!ret.empty() && (ret.back() == '\r' || ret.back() == '\n')) {
            ret.pop_back();
        }

        return ret;
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) : fname(fname) {
        init_buffered_io(mode);
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            DWORD error = ERROR_SUCCESS;
            if (!init_direct_io(error)) {
                LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                               fname, GetErrorMessageWin32(error).c_str());
            }
        }
    }

    bool init_direct_io(DWORD& error) {
        error = ERROR_SUCCESS;
        alignment = 1;

        fp_win32_direct = ReOpenFile(
            fp_win32,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_NO_BUFFERING);

        if (fp_win32_direct == INVALID_HANDLE_VALUE) {
            error = GetLastError();
            return false;
        }

        const bool ok = [&]() -> bool {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
            FILE_STORAGE_INFO storage_info{};
            if (!GetFileInformationByHandleEx(
                    fp_win32_direct,
                    FileStorageInfo,
                    &storage_info,
                    static_cast<DWORD>(sizeof(storage_info)))) {
                error = GetLastError();
                return false;
            }

            alignment = std::max<size_t>({
                static_cast<size_t>(storage_info.LogicalBytesPerSector),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance),
                static_cast<size_t>(storage_info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity)
            });
#else
            error = ERROR_NOT_SUPPORTED;
            return false;
#endif
            // Required for bit-mask rounding and aligned allocation schemes.
            if (alignment <= 1 || (alignment & (alignment - 1)) != 0) {
                error = ERROR_NOT_SUPPORTED;
                return false;
            }

            // ReOpenFile creates a distinct handle; explicitly start direct I/O at offset 0.
            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(fp_win32_direct, zero, nullptr, FILE_BEGIN)) {
                error = GetLastError();
                return false;
            }

            return true;
        }();

        if (!ok) {
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            return false;
        }

        LLAMA_LOG_INFO("%s: file '%s' opened with unbuffered I/O (alignment: %zu bytes)\n",
                       __func__, fname.c_str(), alignment);
        return true;
    }

    void init_buffered_io(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("tell error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t read_offset = tell();
        if (read_offset > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (!has_direct_io()) {
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);
                DWORD chunk_read = 0;
                BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
                                       to_read, &chunk_read, NULL);
                if (!result) {
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
                }
                if (chunk_read < to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += chunk_read;
            }
            return;
        }

        DWORD error = ERROR_SUCCESS;
        if ((read_offset & (alignment - 1)) != 0 ||
            (len & (alignment - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) != 0) {
            error = ERROR_INVALID_PARAMETER;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = read_offset;
            if (!SetFilePointerEx(fp_win32_direct, li, NULL, FILE_BEGIN)) {
                error = GetLastError();
            }
        }

        size_t bytes_read = 0;
        const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);
        while (error == ERROR_SUCCESS && bytes_read < len) {
            const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
                                   to_read, &chunk_read, NULL);
            if (!result) {
                error = GetLastError();
                if (error == ERROR_HANDLE_EOF && bytes_read == size - read_offset) {
                    error = ERROR_SUCCESS;
                    break;
                }
                break;
            }

            bytes_read += chunk_read;
            if (chunk_read < to_read) {
                if (bytes_read == size - read_offset) {
                    break;
                }
                error = ERROR_HANDLE_EOF;
            }
        }

        if (error == ERROR_INVALID_PARAMETER || error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), GetErrorMessageWin32(error).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(read_offset, SEEK_SET);
            read_raw_unsafe(ptr, len);
            return;
        }
        if (error != ERROR_SUCCESS) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(error).c_str()));
        }

        seek(len > size - read_offset ? size : read_offset + len, SEEK_SET);
    }

    void read_aligned_chunk(void * dest, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        const size_t aligned_offset = offset & ~(alignment - 1);
        const size_t offset_from_alignment = offset - aligned_offset;
        const size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        struct aligned_buffer_deleter {
            void operator()(void * p) const { _aligned_free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(_aligned_malloc(buffer_size, alignment));
        if (!buffer) {
            LLAMA_LOG_WARN("%s: Falling back to buffered I/O due to %s\n",
                           __func__, GetErrorMessageWin32(ERROR_NOT_ENOUGH_MEMORY).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t chunk_skip = std::min(skip, n);
            const size_t count = std::min(n - chunk_skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + chunk_skip, count);

            copied += count;
            skip   -= chunk_skip;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, LLAMA_DIRECT_IO_BUFFER_SIZE);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fp_win32_direct != INVALID_HANDLE_VALUE && alignment > 1;
    }

    ~impl() {
        if (fp_win32_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(fp_win32_direct);
        }
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    std::string fname;
#else
    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#ifdef __linux__
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                LLAMA_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
#endif
        init_fp(mode);
    }

#ifdef __linux__
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            fstat(fd, &file_stats);

            size = file_stats.st_size;
            alignment = file_stats.st_blksize;

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }
#endif

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            off_t ret = llama_mmap_ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = llama_mmap_fseek(fp, offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t read_offset = tell();
            const size_t to_read = std::min(len, size - read_offset);

            std::size_t ret = std::fread(ptr, to_read, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (to_read > 0 && ret != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
        } else {
            size_t bytes_read = 0;
            while (bytes_read < len) {
                const size_t to_read = len - bytes_read;
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EFAULT || errno == EINVAL) {
                        LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                                       __func__, fname.c_str(), strerror(errno));
                        const size_t read_offset = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(read_offset, SEEK_SET);
                        read_raw_unsafe(ptr, len);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        size_t offset = tell();
        off_t aligned_offset = offset & ~(alignment - 1);
        off_t offset_from_alignment = offset - aligned_offset;
        size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);

        // stage through a bounded buffer, so that a large tensor is not held in memory twice while it loads
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        void * raw_buffer = llama_aligned_alloc(alignment, buffer_size);
        if (!raw_buffer) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O: cannot allocate a %zu-byte aligned read buffer\n",
                           __func__, fname.c_str(), buffer_size);
            close(fd);
            fd = -1;
            alignment = 1;
            init_fp("rb");
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        struct aligned_buffer_deleter {
            void operator()(void * p) const { llama_aligned_free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(raw_buffer);

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t count = std::min(n - skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + skip, count);

            copied += count;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;
#endif

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

#if defined(_POSIX_MAPPED_FILES)
const bool llama_file::TEMP_SUPPORTED = true;
#else
const bool llama_file::TEMP_SUPPORTED = false;
#endif

std::unique_ptr<llama_file> llama_file::create_temp(const std::string & directory) {
#if defined(_POSIX_MAPPED_FILES)
    std::string pattern = directory + "/llama-weights-XXXXXX";
    const int fd = mkstemp(pattern.data());
    if (fd < 0) {
        throw std::runtime_error("cannot create disk-backed weights in " + directory +
                                 ": " + strerror(errno) + "; select a writable disk directory with LLAMA_CACHE");
    }
    if (unlink(pattern.c_str()) != 0) {
        const std::string error = strerror(errno);
        close(fd);
        throw std::runtime_error("cannot unlink temporary weights: " + error);
    }
    FILE * fp = fdopen(fd, "w+b");
    if (!fp) {
        close(fd);
        throw std::runtime_error("cannot wrap temporary weights handle");
    }
    try {
        auto file = std::make_unique<llama_file>(fp);
        file->pimpl->owns_fp = true;
        return file;
    } catch (...) {
        fclose(fp);
        throw;
    }
#else
    (void) directory;
    throw std::runtime_error("disposable file backing is not supported on this platform");
#endif
}

void llama_file::sync_write() {
    if (fflush(pimpl->fp) != 0) {
        throw std::runtime_error("flushing prepared weights failed: " + std::string(strerror(errno)));
    }
#if defined(_POSIX_MAPPED_FILES)
    if (fsync(file_id()) != 0) {
        throw std::runtime_error("syncing prepared weights failed: " + std::string(strerror(errno)));
    }
#endif
}

void llama_file::finish_write() {
    sync_write();
    seek(0, SEEK_END);
    pimpl->size = tell();
    seek(0, SEEK_SET);
}

void llama_file::advise_random(bool enabled) const {
#ifdef __linux__
    const int err = posix_fadvise(file_id(), 0, 0, enabled ? POSIX_FADV_RANDOM : POSIX_FADV_NORMAL);
    if (err) {
        LLAMA_LOG_WARN("warning: file read-ahead hint failed: %s\n", strerror(err));
    }
#else
    GGML_UNUSED(enabled);
#endif
}

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

const char * llama_file::path() const { return pimpl->fname.c_str(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }

// Safety: an O_DIRECT read must never land in pinned or cudaHostRegister'ed pages (UVM in HMM mode can panic the
// machine). Reads len bytes at the current position into the plain bounce buffer in chunks of at most bounce_size,
// copying each chunk to dst. For a direct-I/O file, len, bounce_size and the bounce address must be aligned to
// read_alignment(); dst may be any memory, pinned included.
void llama_file::read_raw_bounced(void * dst, size_t len, void * bounce, size_t bounce_size) {
    for (size_t done = 0; done < len; ) {
        const size_t n = std::min(bounce_size, len - done);
        read_raw_unsafe(bounce, n);
        memcpy((char *) dst + done, bounce, n);
        done += n;
    }
}

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

size_t llama_mmap_prefetch_budget(uint64_t available) {
    constexpr uint64_t MiB = 1ull << 20;
    if (available <= (5ull << 30)) { return 0; }
    const uint64_t spare = (available - (5ull << 30)) / MiB;
    const uint64_t budget = (spare / 5) * 4 + (spare % 5) * 4 / 5;
    return size_t(std::min<uint64_t>(budget, SIZE_MAX / MiB)) * size_t(MiB);
}

size_t llama_mmap_prefetch_take(size_t & remaining, size_t requested) {
    constexpr size_t MiB = 1u << 20;
    // Charge a whole MiB for the last partial file page, rather than carrying
    // sub-page credit to the next shard and exceeding the total physical budget.
    remaining -= remaining % MiB;
    const size_t bytes = std::min(remaining, requested);
    if (bytes) { remaining -= ((bytes - 1) / MiB + 1) * MiB; }
    return bytes;
}

#if defined(_POSIX_MAPPED_FILES) || defined(_WIN32)
// merge `ranges` and return their complement within [0, limit)
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    llama_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}
#endif

struct llama_mmap::impl {
    // [WINRELEASE] set when the backing view is gone (Windows: after the last unmap_fragment)
    bool released_flag = false;

#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            llama_mmap::prefetch_limit limit, void * limit_data) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // fork: MAP_POPULATE faults the whole map, beyond a finite prefetch budget.
        if (!limit && prefetch >= size && prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
#endif
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        // The policy sees available RAM after the map exists, before faulting pages.
        if (limit && prefetch) { prefetch = std::min(prefetch, limit(std::min(size, prefetch), limit_data)); }

        // page-aligned madvise over [beg, end), clamped to the file
        auto advise = [&](size_t beg, size_t end, int advice, const char * name) {
            const size_t page_size = sysconf(_SC_PAGESIZE);
            beg = beg & ~(page_size - 1);
            end = std::min((end + page_size - 1) & ~(page_size - 1), file->size());
            if (beg >= end) {
                return;
            }
            if (posix_madvise((char *) addr + beg, end - beg, advice)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
                advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        for (const auto & range : lazy_ranges) {
            advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        // Only what this mapping still holds: a part given back earlier may belong to another allocation by now.
        for (const auto & frag : mapped_fragments) {
            const size_t beg = std::max(first, frag.first), end = std::min(last, frag.second);
            if (beg < end && munmap((uint8_t *) addr + beg, end - beg)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    // [WINRELEASE] the file view is released once every range the mapping covered has been unmapped.
    // Windows counts a section view's touched pages in the process working set and its commit in
    // PrivateMemorySize64 even for a read-only FILE_MAP_READ view, so a fully uploaded model file
    // (all tensors copied to the GPU) would otherwise keep its whole size charged for the life of
    // the model. released_flag marks the view gone; the object stays alive but addr() is dead.
    llama_mmap::ranges live_ranges; // what the view still backs, [first, last) within the file

    void release_view() {
        if (released_flag) {
            return;
        }
        if (addr && !UnmapViewOfFile(addr)) {
            LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n", llama_format_win_err(GetLastError()).c_str());
        }
        if (hMapping && !CloseHandle(hMapping)) {
            LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n", llama_format_win_err(GetLastError()).c_str());
        }
        addr = nullptr;
        hMapping = nullptr;
        released_flag = true;
    }

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            llama_mmap::prefetch_limit limit, void * limit_data) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        // [WINRELEASE] the view initially backs the whole file; unmap_fragment() subtracts from this
        live_ranges.push_back({ 0, size });

        if (limit && prefetch) { prefetch = std::min(prefetch, limit(std::min(size, prefetch), limit_data)); }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            // [WINPF] an unbudgeted whole-file prefetch (prefetch == (size_t) -1) pulls every byte of the
            // model file into the working set at boot; on a host whose RAM cannot hold the model that fills
            // the standby list and collapses ullAvailPhys before a single token is processed. Cap the boot
            // read-ahead with the spare-RAM budget the fit path uses (80% of what is free above a 5 GiB
            // floor; 0 when little is free), so tensors about to be uploaded stream in at read speed while
            // the standby list stays within what the host can keep. LLAMA_MMAP_BOOT_PREFETCH=1 restores the
            // unbudgeted whole-file read-ahead; =0 skips the boot prefetch entirely.
            size_t prefetch_bytes = std::min(size, prefetch);
            const char * boot_env = getenv("LLAMA_MMAP_BOOT_PREFETCH");
            const bool boot_forced = boot_env && atoi(boot_env) != 0;
            if (prefetch == (size_t) -1 && !boot_forced) {
                if (boot_env && std::strcmp(boot_env, "0") == 0) {
                    prefetch_bytes = 0;
                } else {
                    uint64_t available = 0;
                    try { available = llama_moe_arena::available_memory(); }
                    catch (...) { /* Unknown RAM: no boot read-ahead. */ }
                    prefetch_bytes = std::min(prefetch_bytes, llama_mmap_prefetch_budget(available));
                }
                if (prefetch_bytes < std::min(size, prefetch)) {
                    LLAMA_LOG_INFO("boot PrefetchVirtualMemory capped to %zu of %zu MiB (spare-RAM budget; "
                            "LLAMA_MMAP_BOOT_PREFETCH=1 restores the old whole-file read-ahead)\n",
                            prefetch_bytes >> 20, std::min(size, prefetch) >> 20);
                }
            }

            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, prefetch_bytes)) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        if (released_flag || first >= last) {
            return;
        }
        // subtract [first, last) from the live ranges; when nothing is left, release the whole view
        llama_mmap::ranges res;
        for (const auto & range : live_ranges) {
            if (range.second <= first || range.first >= last) {
                res.push_back(range);
                continue;
            }
            if (range.first < first) {
                res.push_back({ range.first, first });
            }
            if (range.second > last) {
                res.push_back({ last, range.second });
            }
        }
        live_ranges = std::move(res);
        if (live_ranges.empty()) {
            release_view();
        } else if (addr != nullptr && llama_mlock::total_locked_bytes() == 0) {
            static const bool win_unlock_on = []() {
                const char * e = getenv("LLAMA_MMAP_WIN_UNLOCK");
                return !(e && e[0] != '\0' && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 || std::strcmp(e, "off") == 0));
            }();
            if (win_unlock_on) {
                // Trim unlocked clean file-backed pages from the process working set to the standby list
                // (mirrors Linux munmap/MADV_DONTNEED when parts of the GGUF mapping remain live on CPU).
                // Keep boundary pages intact so neighboring tensors sharing a page are unaffected.
                SYSTEM_INFO si;
                GetSystemInfo(&si);
                const size_t page = si.dwPageSize > 0 ? (size_t) si.dwPageSize : 4096u;
                const size_t f_clamped = std::min(first, size);
                const size_t l_clamped = std::min(last, size);
                const size_t lo = (f_clamped + page - 1) & ~(page - 1);
                const size_t hi = l_clamped & ~(page - 1);
                if (hi > lo) {
                    (void) VirtualUnlock((uint8_t *) addr + lo, hi - lo);
                }
            }
        }
    }

    ~impl() {
        if (released_flag) {
            return;
        }
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            llama_mmap::prefetch_limit limit, void * limit_data) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);
        GGML_UNUSED(limit);
        GGML_UNUSED(limit_data);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges, prefetch_limit limit, void * limit_data)
        : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges, limit, limit_data)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

void llama_mmap::advise_random(size_t first, size_t last, bool enabled) const {
#ifdef _POSIX_MAPPED_FILES
    const size_t page = sysconf(_SC_PAGESIZE);
    first -= first % page;
    last = std::min(last, size());
    if (first >= last) {
        return;
    }
    const int err = posix_madvise(static_cast<char *>(addr()) + first, last - first,
                                  enabled ? POSIX_MADV_RANDOM : POSIX_MADV_NORMAL);
    if (err) {
        LLAMA_LOG_WARN("warning: mapped read-ahead hint failed: %s\n", strerror(err));
    }
#else
    GGML_UNUSED(first);
    GGML_UNUSED(last);
    GGML_UNUSED(enabled);
#endif
}

void llama_mmap::drop_pages(size_t first, size_t last) const {
#ifdef __linux__
    const size_t page = sysconf(_SC_PAGESIZE);
    first = (first + page - 1) & ~(page - 1);
    last  = std::min(last, size()) & ~(page - 1);
    // a hint: locked pages refuse it and stay
    if (first < last) { (void) madvise(static_cast<char *>(addr()) + first, last - first, MADV_DONTNEED); }
#else
    GGML_UNUSED(first);
    GGML_UNUSED(last);
#endif
}

bool llama_mmap::populate(size_t first, size_t last) const {
#ifdef __linux__
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    const size_t page = sysconf(_SC_PAGESIZE);
    first -= first % page;
    last = std::min(last, size());
    if (first >= last) {
        return false;
    }
    char * beg = static_cast<char *>(addr()) + first;
    std::vector<unsigned char> vec((last - first + page - 1) / page);
    if (mincore(beg, last - first, vec.data()) != 0) {
        return false;
    }
    size_t n_cached = 0;
    for (unsigned char v : vec) {
        n_cached += v & 1;
    }
    if (n_cached * 10 < vec.size() * 9) {
        return false;
    }
    return madvise(beg, last - first, MADV_POPULATE_READ) == 0;
#else
    GGML_UNUSED(first);
    GGML_UNUSED(last);
    return false;
#endif
}

bool llama_mmap::released() const { return pimpl->released_flag; }

void llama_mmap::remap_private_writable(llama_file * file, size_t first, size_t last) {
#ifdef _POSIX_MAPPED_FILES
    const size_t page = sysconf(_SC_PAGESIZE);
    if (first >= last || last > size() || last > SIZE_MAX - (page - 1)) {
        throw std::runtime_error("invalid private tensor mapping range");
    }
    first &= ~(page - 1);
    last = (last + page - 1) & ~(page - 1);
    void * target = (char *) addr() + first;
    if (mmap(target, last - first, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE, file->file_id(), first) == MAP_FAILED) {
        throw std::runtime_error(format("private tensor remap failed: %s", strerror(errno)));
    }
#else
    GGML_UNUSED(file);
    GGML_UNUSED(first);
    GGML_UNUSED(last);
    throw std::runtime_error("private tensor remap unsupported on this platform");
#endif
}

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

// llama_mlock

static std::atomic<size_t> g_llama_mlock_total_bytes{0};

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        // visionOS/tvOS/Haiku don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on these platforms
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    ~impl() {
        if (size > 0) {
            g_llama_mlock_total_bytes.fetch_sub(size, std::memory_order_relaxed);
        }
    }

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        if (granularity == 0 || target_size > SIZE_MAX - (granularity - 1)) {
            LLAMA_LOG_WARN("warning: mlock size alignment overflows\n");
            failed_already = true;
            return;
        }
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            const size_t delta = target_size - size;
            if (raw_lock((uint8_t *) addr + size, delta)) {
                size = target_size;
                g_llama_mlock_total_bytes.fetch_add(delta, std::memory_order_relaxed);
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }
size_t llama_mlock::locked_size() const { return pimpl->size; }
size_t llama_mlock::total_locked_bytes() { return g_llama_mlock_total_bytes.load(std::memory_order_relaxed); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

void llama_prefetch(llama_memory_ranges mr, std::atomic<size_t> * remaining, uint64_t available) {
#if defined(__linux__) || defined(__APPLE__) || (defined(_WIN32) && _WIN32_WINNT >= 0x602)
    if (mr.empty()) {
        return;
    }

#if defined(_WIN32)
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    // [PLEMT] one resolution shared with the PLE prefetch readers (llama_ple_prefetch::resolve_win_prefetch)
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) llama_ple_prefetch::resolve_win_prefetch();
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
#else
    static const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    if (remaining) {
        const size_t safe = llama_mmap_prefetch_budget(available);
        size_t current = remaining->load(std::memory_order_relaxed);
        while (current > safe && !remaining->compare_exchange_weak(current, safe, std::memory_order_relaxed)) {}
        if (current == SIZE_MAX) {
            LLAMA_LOG_INFO("RAM fit: later page prefetch limited to %zu MiB to leave 5 GiB free and reserve RAM for other caches\n", safe >> 20);
        }
    }
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
#if defined(_WIN32)
    // [PLEMT] opt-in, same knob as the Linux branch below: LLAMA_PREFETCH_THREADS=N issues the merged ranges from N
    // threads, each calling PrefetchVirtualMemory with its own batch of entries, so the SSD queue stays full while
    // one thread's batch is being processed. Reads only; one call below when N is 1 or unset.
    static const int n_threads = [] {
        const char * v = getenv("LLAMA_PREFETCH_THREADS");
        const int n = v ? std::max(1, std::min(64, atoi(v))) : 1;
        if (n > 1) {
            LLAMA_LOG_INFO("llama_prefetch: [PLEMT] %d threads (LLAMA_PREFETCH_THREADS)\n", n);
        }
        return n;
    }();
    // collect the mr and prefetch them in one call, so the reads can be issued concurrently
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    auto issue = [&]() {
        entries.push_back({ (PVOID) begin, (SIZE_T) (end - begin) });
        return true;
    };
#else
    // [PLEMT] opt-in: LLAMA_PREFETCH_THREADS=N issues the merged ranges from N threads. One thread calling
    // madvise(MADV_WILLNEED) one range at a time keeps few reads in flight, and a 12,288-token Flash-Next ubatch
    // touches ~130K scattered pages of the PLE table; N threads keep the SSD queue full. Reads only.
    static const int n_threads = [] {
        const char * v = getenv("LLAMA_PREFETCH_THREADS");
        const int n = v ? std::max(1, std::min(64, atoi(v))) : 1;
        if (n > 1) {
            LLAMA_LOG_INFO("llama_prefetch: [PLEMT] %d threads (LLAMA_PREFETCH_THREADS)\n", n);
        }
        return n;
    }();
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    auto issue = [&]() {
        if (n_threads > 1) {
            merged.emplace_back(begin, end);
            return true;
        }
        if (madvise((void *) begin, end - begin, MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return false;
        }
        return true;
    };
#endif
    auto prefetch = [&]() {
        if (remaining) {
            size_t current = remaining->load(std::memory_order_relaxed);
            size_t bytes;
            do {
                bytes = std::min(end - begin, current - current % page);
            } while (!remaining->compare_exchange_weak(current, current - bytes, std::memory_order_relaxed));
            if (bytes == 0) { return true; }
            end = begin + bytes;
        }
        return issue();
    };
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        if (range.size > UINTPTR_MAX - pointer || pointer + range.size > UINTPTR_MAX - (page - 1)) {
            continue; // Invalid advice must not wrap to unrelated memory.
        }
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            if (!prefetch()) {
                return;
            }
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        prefetch();
    }
#if !defined(_WIN32)
    if (!merged.empty()) {
        // [PLEMT] at least ~1K ranges per thread, so small calls (decode) stay on this thread
        const size_t n_t = std::min<size_t>((size_t) n_threads, (merged.size() + 1023) / 1024);
        std::atomic<bool> failed{false};
        auto work = [&](size_t t) {
            const size_t a = merged.size() * t / n_t;
            const size_t b = merged.size() * (t + 1) / n_t;
            for (size_t k = a; k < b && !failed.load(std::memory_order_relaxed); ++k) {
                if (madvise((void *) merged[k].first, merged[k].second - merged[k].first, MADV_WILLNEED) != 0) {
                    failed = true;
                }
            }
        };
        std::vector<std::thread> workers;
        for (size_t t = 1; t < n_t; ++t) {
            workers.emplace_back(work, t);
        }
        work(0);
        for (auto & w : workers) {
            w.join();
        }
        if (failed) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed\n");
        }
    }
#endif
#if defined(_WIN32)
    if (!entries.empty()) {
        // [PLEMT] split the collected entries across the worker threads (same ~1K entries per thread floor as the
        // Linux branch); one PrefetchVirtualMemory call per thread keeps the single-thread path unchanged.
        const size_t n_t = std::min<size_t>((size_t) n_threads, std::min<size_t>(entries.size(), (entries.size() + 1023) / 1024));
        auto issue_batch = [&](size_t a, size_t b) {
            if (a < b && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) (b - a), entries.data() + a, 0)) {
                LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        };
        if (n_t <= 1) {
            issue_batch(0, entries.size());
        } else {
            std::atomic<bool> failed{false};
            auto work = [&](size_t t) {
                const size_t a = entries.size() * t / n_t;
                const size_t b = entries.size() * (t + 1) / n_t;
                if (a >= b || failed.load(std::memory_order_relaxed)) {
                    return;
                }
                if (!pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) (b - a), entries.data() + a, 0)) {
                    failed = true;
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(n_t - 1);
            for (size_t t = 1; t < n_t; ++t) {
                workers.emplace_back(work, t);
            }
            work(0);
            for (auto & w : workers) {
                w.join();
            }
        }
    }
#endif
#else
    GGML_UNUSED(mr);
    GGML_UNUSED(remaining);
    GGML_UNUSED(available);
#endif
}

size_t llama_path_max() {
    return PATH_MAX;
}
