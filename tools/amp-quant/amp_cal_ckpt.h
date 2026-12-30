#pragma once

// Checkpoint file for llama-amp-cal Pass 1 (the Hessian accumulation, hours long, tens of GiB of host state).
// The accumulators are streamed straight from the live vectors to disk (no extra RAM copy), written to <path>.tmp and renamed over <path>
// only when complete, so the previous checkpoint survives until the new one is whole. Format (little endian host assumed):
// "AMPCKPT1" | u32 version | u32 0 | u64 blob_len | blob | payload spans | u64 hash(blob+payload) | "AMPCEND1"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct CkptGroup {
    uint32_t    gid = 0;
    uint32_t    kind = 0;        // AmpHessKind
    int64_t     K = 0;
    int64_t     n_experts = 1;
    std::string rep_name;
    double      shared_ntok = 0.0;
    uint64_t    n_triu = 0, n_diag = 0, n_counts = 0, n_etriu = 0, n_w = 0, n_w2 = 0;   // element counts of the six arrays
};

struct CkptGate {
    int32_t  layer = -1;
    int64_t  n_expert = 0;
    uint64_t events = 0;
};

struct CkptHeader {
    std::array<uint8_t, 32> model_sha{}, ple_sha{}, corpus_sha{};
    uint64_t    model_size = 0, ple_size = 0;
    std::string cfg;             // canonical "key=value;..." of every option that changes the accumulated numbers
    std::string arch;
    std::string plan;            // numerical backend settings (cuda on/off, Gram kernel, cuBLAS math mode, ...): must match to resume
    int32_t     ngl = -1;        // effective GPU layer count of the saving run (a resume reuses it, no automatic rebalance)
    int32_t     short_ub = 0, short_ctx = 0, short_kv = 0;   // effective short-pass context plan (0 = not created yet)
    int32_t     deep_ub = 0, deep_ctx = 0, deep_kv = 0;      // effective deep-pass context plan (0 = not created yet)
    // progress
    uint32_t    phase = 0;       // 0 short/medium pass, 1 deep pass, 2 top-up pass, 3 Pass 1 finished
    uint64_t    total_toks = 0, deep_toks = 0, chunks_done = 0, short_doc_idx = 0, short_repeated_toks = 0;
    uint64_t    deep_unique = 0, deep_repeated = 0, deep_next_seq = 0;
    int32_t     max_depth = 0;
    double      elapsed_prev_sec = 0.0;   // calibration wall time spent before this checkpoint (all sessions)
    std::vector<uint64_t> short_doc_offs, short_doc_fed;
    uint64_t    unmatched_weight_ops = 0, gate_unmatched = 0, gate_nonfinite = 0;
    std::vector<CkptGroup> groups;
    std::vector<CkptGate>  gates;

    uint64_t payload_bytes() const;
};

struct CkptSpan { const void * p; uint64_t bytes; };
struct CkptSpanMut { void * p; uint64_t bytes; };

// Atomic rename that never replaces an existing `to`. Linux: renameat2(RENAME_NOREPLACE); fallback hard link + CHECKED unlink. Returns false with *err_no = errno
// (EEXIST when `to` exists). When the fallback's unlink fails both names stay: *aliased = true and the caller must refuse to open either for writing.
bool amp_rename_noreplace(const std::string & from, const std::string & to, int * err_no, bool * aliased);

// Free bytes where `path` will be created (0 and *err set when unknown).
uint64_t ckpt_free_bytes(const std::string & path);

// Atomic write: <path>.tmp then rename. Returns false (tmp removed) on any failure; never throws. secs/bytes_out are optional.
// no_replace: publish only if `path` does not exist at the moment of publication (atomic: link() / MoveFile without replace) - used for the FIRST generation of a run, so a
// checkpoint that appeared meanwhile is never overwritten; false with err set when it exists.
bool ckpt_write(const std::string & path, const CkptHeader & h, const std::vector<CkptSpan> & payload,
                double * secs, uint64_t * bytes_out, std::string * err, bool no_replace = false);

// One immutable checkpoint generation read through ONE open handle: the header and the payload always come from the same inode, even if
// another process renames a newer checkpoint over the path in between.
class CkptReader {
public:
    CkptReader() = default;
    ~CkptReader() { close(); }
    CkptReader(const CkptReader &) = delete;
    CkptReader & operator=(const CkptReader &) = delete;
    // Validates magic, version, header checksum, header sanity (bounded counts, known kinds) and the exact file length.
    bool open(const std::string & path, CkptHeader & h, std::string * err);
    // Streams the payload into pre-sized buffers (same span order ckpt_write got) and verifies the trailer hash.
    bool read_payload(const CkptHeader & h, const std::vector<CkptSpanMut> & payload, std::string * err);
    void close();
private:
    void *      f_ = nullptr;
    std::string path_;
    uint64_t    blob_end_ = 0;
};

// Convenience: header only (tests, diagnostics).
bool ckpt_read_header(const std::string & path, CkptHeader & h, uint64_t * blob_end_off, std::string * err);

// Double-buffered asynchronous checkpoint writer for Pass 1.
// When host RAM headroom allows (free RAM >= payload + 8 GiB, or caller overrides max_snapshot_bytes),
// copies live accumulator spans into a reusable staging buffer and flushes to disk on a dedicated
// background thread via atomic ckpt_write(). Falls back cleanly to synchronous ckpt_write() if RAM is
// tight or AMP_CAL_ASYNC_CKPT=0. The calibration uses it only with AMP_CAL_ASYNC_CKPT=1.
struct AmpAsyncCkptResult {
    bool        submitted_async = false;
    bool        ok              = true;
    double      copy_sec        = 0.0;
    double      write_sec       = 0.0;
    uint64_t    bytes           = 0;
    std::string path;
    std::string err;
    uint64_t    total_toks      = 0;
    uint32_t    phase           = 0;
    uint64_t    deep_next_seq   = 0;
    int32_t     deep_ctx        = 0;
};

class AmpAsyncCkptWriter {
public:
    AmpAsyncCkptWriter() = default;
    ~AmpAsyncCkptWriter();
    AmpAsyncCkptWriter(const AmpAsyncCkptWriter &) = delete;
    AmpAsyncCkptWriter & operator=(const AmpAsyncCkptWriter &) = delete;

    // Host RAM bytes available (0 if unknown).
    static uint64_t avail_host_ram_bytes();

    // True when an async RAM snapshot of `payload_bytes` fits safely without starving the run.
    static bool can_snapshot_async(uint64_t payload_bytes, uint64_t min_headroom_bytes = (8ULL << 30));

    // Waits for any in-flight write, returning its result in `out_prev` (if any).
    bool wait_pending(AmpAsyncCkptResult * out_prev = nullptr);

    // Submits a checkpoint. Always waits for any prior in-flight write first (double-buffered, max 1 in-flight).
    // Returns false if a synchronous write failed or `no_replace` refused publication.
    // Async write outcomes are reported via `out_prev` on the next submit() or wait_pending()/flush().
    bool submit(
            const std::string & path,
            const CkptHeader & h,
            const std::vector<CkptSpan> & payload,
            bool no_replace,
            bool allow_async,
            AmpAsyncCkptResult * out_prev,
            AmpAsyncCkptResult * out_sync,
            uint64_t min_headroom_bytes = (8ULL << 30));

    // Blocks until any in-flight write finishes and frees the staging buffer.
    bool flush(AmpAsyncCkptResult * out_prev = nullptr);

    bool has_pending() const;

private:
    struct State;
    State * state_ = nullptr;
};

} // namespace amp
