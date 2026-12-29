#pragma once

#include <cstdint>
#include <atomic>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>
#include <string>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    // Disposable disk backing, owned until the last mapping/handle is closed.
    static const bool TEMP_SUPPORTED;
    static std::unique_ptr<llama_file> create_temp(const std::string & directory);
    void sync_write(); // drain buffered writes without changing the file position
    void finish_write();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    void read_raw_bounced(void * dst, size_t len, void * bounce, size_t bounce_size); // O_DIRECT-safe read into pinned dst
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;
    // Best-effort read-ahead hint for this open handle; false restores NORMAL.
    void advise_random(bool enabled) const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Optional prefetch gets the 80% spare-RAM budget above a 5 GiB floor (so a mapped file that fits is read ahead whole).
// Other shares stay reserved for expert storage, staging and later caches.
size_t llama_mmap_prefetch_budget(uint64_t available);
size_t llama_mmap_prefetch_take(size_t & remaining, size_t requested);

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    using prefetch_limit = size_t (*)(size_t requested, void * data) noexcept;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {}, prefetch_limit limit = nullptr, void * limit_data = nullptr);
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);
    void remap_private_writable(struct llama_file * file, size_t first, size_t last);
    // Give up the resident pages wholly inside [first, last); the range stays mapped and is read from the file again on use.
    void drop_pages(size_t first, size_t last) const;
    // Best-effort hint over a live mapped range; false restores NORMAL.
    void advise_random(size_t first, size_t last, bool enabled) const;
    // Best-effort: map [first, last) now if it is page-cached, so its first touch does not fault.
    bool populate(size_t first, size_t last) const;

    // [WINRELEASE] true when this mapping no longer backs anything the process can read (every range it
    // covered was released with unmap_fragment): on Windows that means the MapViewOfFile view and the
    // file-mapping handle are gone and the file's commit charge and working-set pages are freed. The object
    // stays alive (addr() becomes nullptr) and MUST NOT be dereferenced afterwards.
    bool released() const;

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);
    size_t locked_size() const;

    static size_t total_locked_bytes();

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr, std::atomic<size_t> * remaining = nullptr, uint64_t available = 0);

size_t llama_path_max();
