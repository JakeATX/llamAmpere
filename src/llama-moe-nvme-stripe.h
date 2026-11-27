#pragma once

// fork (NVSTRIPE, backlog BC-NV1): striped reads across two drives for the NVMe expert tier (llama-moe-nvme.h).
// Off by default; it needs LLAMA_MOE_NVME_TIER=1 and LLAMA_MOE_NVME_STRIPE2=<path>.
//
// The second drive holds a plain byte-identical copy of the model file, made by the user (cp). No file or tensor
// format is involved: the reader alternates fixed-size stripes of the file's own offsets between the two copies
// (even stripes from the model file, odd stripes from the copy) and reads the two halves of a request at the same
// time, so a request larger than a stripe loads both drives. The bytes are the file's either way.
//
// At open the copy must have the model file's size and the same content fingerprint (sampled 4 KiB blocks); every
// registered expert tensor range is sampled again. Any mismatch: one log line, and that file / tensor keeps the
// single-file reader. Any failed read of the copy (error, short read, the file is gone) is read again from the model
// file; after 8 failures in a row the copy is dropped for the rest of the run (one log line).
//
// Environment (read when a tensor is registered with the tier):
//   LLAMA_MOE_NVME_STRIPE2=<path>   the copy on the second drive (default unset: the single-file reader, as before)
//   LLAMA_MOE_NVME_STRIPE_KIB=N     stripe size in KiB (default 1024, 4..1048576, a multiple of 4)
//   LLAMA_MOE_NVME_STRIPE_HELPERS=N persistent threads (1..64) that read the copy's half of a large request (default 0:
//                                   a new thread per request of >= 256 KiB on the copy, as in the first version)

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_moe_nvme_stripe_stats {
    uint64_t bytes0         = 0; // bytes read from the model file by striped requests (fallback bytes included)
    uint64_t bytes1         = 0; // bytes read from the copy and returned
    uint64_t requests       = 0; // requests that read from the copy
    uint64_t fallbacks      = 0; // stripes of the copy that failed and were read from the model file
    uint64_t fallback_bytes = 0;
    bool     direct1        = false; // the copy is read with O_DIRECT
    bool     dropped        = false; // the copy was dropped after repeated failures
    uint64_t helped         = 0; // requests whose copy half ran on a persistent helper (LLAMA_MOE_NVME_STRIPE_HELPERS)
    size_t   helpers        = 0; // persistent helper threads started
};

class llama_moe_nvme_stripe {
public:
    // test hook: stands in for pread() on the copy
    typedef int64_t (*pread_fn)(int fd, void * buf, size_t n, int64_t off);

    // the copy at `path` of the file behind fd0, or nullptr (one log line with the reason): path missing, the same
    // file, another size, another fingerprint. stripe_bytes is rounded down to a multiple of 4 KiB (at least 4 KiB).
    static std::shared_ptr<llama_moe_nvme_stripe> open(int fd0, const char * path, size_t stripe_bytes);
    ~llama_moe_nvme_stripe();

    // pread(fd0, buf, n, off) with the odd stripes read from the copy; same result and same bytes as the plain call.
    // fd0 is the caller's descriptor of the model file (its O_DIRECT mode and buffer alignment rules are the caller's).
    int64_t read_at(int fd0, void * buf, size_t n, int64_t off);

    // sample [off, off + len) of both files (first, middle and last 4 KiB block); false when they differ or a read fails
    bool verify_range(int fd0, size_t off, size_t len);

    llama_moe_nvme_stripe_stats stats() const;
    size_t stripe_bytes() const;
    uint64_t fingerprint() const;
    void set_test_pread(pread_fn fn);
    // test hook: stands in for pread() on the model file's stripes of a striped request (fd0)
    void set_test_pread0(pread_fn fn);

private:
    llama_moe_nvme_stripe();
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// LLAMA_MOE_NVME_STRIPE2, nullptr when unset or empty
const char * llama_moe_nvme_stripe_env_path();
// the process's stripe object for the file behind fd0 (one per file, shared by its tensors), nullptr when the env is
// unset or the copy was refused for this file
std::shared_ptr<llama_moe_nvme_stripe> llama_moe_nvme_stripe_for_fd(int fd0);
// engage proof: prints "llama_moe_nvme_stripe: ENGAGED ..." with the bytes read per drive, and only when bytes were
// really read from the copy in this process; returns whether it printed
bool llama_moe_nvme_stripe_print_engaged(const char * tag);
