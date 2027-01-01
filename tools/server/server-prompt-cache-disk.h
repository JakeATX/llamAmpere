#pragma once

// Disk tier of the server prompt cache.
//
// RAM evictions (and, at shutdown or sleep, every RAM entry) are written here as one file per prompt and
// consulted on a RAM miss. Entries are keyed: the key string describes the model and every setting that
// changes the layout or the meaning of the serialized KV / recurrent state, and an entry whose key does not
// match is never restored. Several servers (different models, different KV settings) can share a directory:
// foreign entries count toward the size limit and the eviction order, but are never read.
//
// file layout (little-endian), version 5:
//   magic "LCPC", u32 version, u64 key_hash, u32 key_len, char key[key_len],
//   u64 n_tokens, i32 tokens[n_tokens], u64 payload_len, payload[payload_len], u64 checksum
// tokens: the text tokens, or for a prompt with image/audio chunks server_tokens::serialize(), which starts with LLAMA_TOKEN_NULL and holds the chunks as placeholders (no pixel or audio data)
// payload:
//   u64 main_len, bytes, u64 drft_len, bytes, u64 spec_len, bytes, u32 n_checkpoints, then per checkpoint:
//   i64 n_tokens, i32 id_task, i32 pos_min, i32 pos_max, u64 len_tgt, bytes, u64 len_dft, bytes, u64 len_spec, bytes
//   then u32 n_lora, f32 lora_scales[n_lora] (the adapter scales the state was computed with)
// checksum: word-wise FNV-1a over every byte before it
//
// Writes go to a ".pc-*.tmp" file that is renamed into place, so a crash never leaves a readable partial
// entry. At startup, stale temp files, files of another format version, truncated files and files whose
// header does not parse are deleted; a checksum mismatch found at read time deletes the file too.
// The eviction order is least recently used: a restore updates the file's modification time like a write does.
// Entries not written or restored for max_age_s seconds are deleted (0 = no age limit).

#include "common.h"
#include "llama.h"
#include "server-prompt-cache-async.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <list>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct server_tokens;

struct server_prompt_disk_entry {
    std::string  file;
    llama_tokens tokens;          // only loaded for entries whose key matches; LLAMA_TOKEN_NULL at media cells
    std::shared_ptr<const server_tokens> media; // the prompt with its placeholder chunks, when it holds media
    std::vector<int64_t> checkpoint_n_tokens;   // n_tokens of non-empty saved checkpoints (for <25% prefix hits)
    size_t       size  = 0;       // bytes on disk
    int64_t      mtime = 0;       // last write or restore (ns since the epoch), defines the eviction order
    int32_t      loop_passes = 0; // loop-adapter pass count active when computed (0 = default / unset)
    bool         match = false;   // key matches this server's model + KV configuration
};

struct server_prompt_disk_record {
    llama_tokens                        tokens;
    std::vector<uint8_t>                main;
    std::vector<uint8_t>                drft;
    std::vector<uint8_t>                spec;
    std::list<common_prompt_checkpoint> checkpoints;
    std::vector<float>                  lora_scales;
    int32_t                             loop_passes = 0;
};

// LLAMA_CACHE_DISK_TIMING=1: log how long the blocking disk operations of the server's main loop take (works with the
// async layer off: that is the baseline arm of a comparison)
inline bool server_prompt_disk_timing() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_CACHE_DISK_TIMING");
        return e && *e && atoi(e) != 0;
    }();
    return v;
}

std::string server_prompt_cache_file_identity(const std::string & path, int split_count = 1);

// The control vectors that the stored states were computed with: file, strength, mode and layer range (as resolved when the
// model was loaded). "" without a vector.
std::string server_prompt_cache_cvec_key(const common_params & params);

std::string server_prompt_cache_routing_key(
        const common_moe_cache_params & params);

// Builds the active NANO-CLIMB unit A prompt-cache key segment covering normalized arithmetic
// switches (without speculative GRAPH_OPT suppression), physical microbatch width, dynamic-ub
// settings, lossless tensor split / overrides, resolved model tensor-to-device placement, and
// backend/device routing (SM count, compiled arch, device eligibility).
// Returns "" when LLAMA_NANO_Q8MV is off or blocked by Q8P, keeping legacy keys byte-identical.
std::string server_prompt_cache_nano_q8mv_key(
        const common_params & params,
        int32_t n_ubatch_tgt,
        int32_t n_batch_tgt,
        int32_t n_ubatch_dft = 0,
        const llama_model * model_tgt = nullptr,
        const llama_model * model_dft = nullptr,
        const std::string & device_sig_override = "",
        const std::string & placement_sig_override = "");

uint64_t server_prompt_disk_hash(const void * data, size_t n, uint64_t seed = 0xcbf29ce484222325ull);

// common prefix of a stored entry and a prompt; media chunks match by id and size
size_t server_prompt_disk_lcp(const server_prompt_disk_entry & e, const server_tokens & tokens);

// common prefix of a pending async write plan and a token list; media chunks match by id and size
size_t server_prompt_disk_plan_lcp(const llama_tokens & plan_idx, const server_tokens * plan_media, const llama_tokens & tokens);
size_t server_prompt_disk_plan_lcp(const llama_tokens & plan_idx, const server_tokens * plan_media, const server_tokens & tokens);

// Compare a prompt-cache candidate against both the current best pick and the original slot state.
// Evaluating eligibility against initial_lcp/initial_keep avoids compounding the restore margin across
// candidates, and the 128-token margin prevents trading retention away for negligible extra tokens.
// Candidates separated by > 128 tokens are order-independent; within <= 128 tokens, the first-seen
// candidate still breaks retention-vs-length tradeoffs.
// A negative initial_keep means no live slot state is being displaced (e.g. empty slot / direct load).
static constexpr bool server_prompt_cache_is_better_match(
        size_t lcp,
        float  f_keep,
        size_t best_lcp,
        float  best_keep,
        float  initial_keep,
        size_t initial_lcp) {
    constexpr size_t margin = 128;
    if (f_keep < 0.25f || lcp <= best_lcp || lcp <= initial_lcp) {
        return false;
    }
    if (best_keep >= 0.0f && f_keep < best_keep && lcp - best_lcp <= margin) {
        return false;
    }
    return initial_keep < 0.0f || lcp - initial_lcp > margin ||
           (initial_lcp < margin && f_keep > initial_keep);
}

static_assert(!server_prompt_cache_is_better_match(262145, 262145.f / 1048576.f, 262144, 1.f, 1.f, 262144), "marginal restore");
static_assert(server_prompt_cache_is_better_match(300000, 0.75f, 100000, 1.f, 1.f, 100000), "longer prefix");
static_assert(!server_prompt_cache_is_better_match(300001, 0.50f, 300000, 1.f, 1.f, 100000), "candidate retention margin");
static_assert(server_prompt_cache_is_better_match(300129, 0.50f, 300000, 1.f, 1.f, 100000), "longer lower retention wins");
static_assert(server_prompt_cache_is_better_match(300001, 0.50f, 300000, 0.50f, 1.f, 100000), "equal retention wins");
static_assert(!server_prompt_cache_is_better_match(300001, 0.24f, 0, -1.f, -1.f, 0), "retention floor");

// the checkpoints of an entry with n_tokens tokens that a keep-newest-plus-doubling-distance policy keeps: the
// ckpt_keep newest, then one each time the distance from the end has doubled; in list order. 0 = all. Used by
// the RAM tier (--cache-ram-checkpoints).
std::vector<const common_prompt_checkpoint *> server_prompt_keep_checkpoints(
        const std::list<common_prompt_checkpoint> & checkpoints, size_t n_tokens, size_t ckpt_keep);

struct server_prompt_disk_tier {
    // free-space query, injectable for tests: returns false when the filesystem cannot be queried
    using space_fn_t = std::function<bool(const std::string & dir, uint64_t & capacity, uint64_t & available)>;

    std::string dir;
    std::string key;
    uint64_t    key_hash = 0;
    size_t      limit    = 0; // bytes, 0 = no limit

    // writes are skipped while the filesystem would have less than guard_floor(capacity) free:
    // guard_frac * capacity, at least guard_abs and (guard_cap > 0) at most guard_cap. Default 5% in [8 GiB, 32 GiB]:
    // a flat 10% kept 183 GiB free on a 1.8 TB drive, so most disks never got a disk cache.
    double      guard_frac = 0.05;
    uint64_t    guard_abs  = 8ull*1024*1024*1024;
    uint64_t    guard_cap  = 32ull*1024*1024*1024; // 0 = no upper bound
    space_fn_t  space_fn;

    // while writes are being skipped, the warning is repeated at most once per this many seconds (0 = every skip)
    double      guard_warn_interval_s = 60.0;
    // monotonic clock in microseconds for the warning rate limit, injectable for tests (default ggml_time_us)
    std::function<int64_t()> clock_us_fn;

    // temp files older than this are leftovers of a crashed writer
    int64_t     tmp_stale_s = 120;

    // entries not written or restored for this many seconds are deleted (0 = no age limit)
    int64_t     max_age_s = 0;

    // all entries in the directory, least recently used first
    std::list<server_prompt_disk_entry> entries;

    // counters (for logs and tests)
    size_t   n_guard_skips      = 0; // writes skipped by the free-space guard since start
    uint64_t bytes_guard_skips  = 0; // bytes those writes would have written
    size_t   n_guard_warnings   = 0; // guard warnings logged (first one + rate-limited repeats)
    size_t   n_removed_bad   = 0;
    bool     guard_active    = false;

    // free space against the guard's floor
    enum space_state { SPACE_UNKNOWN, SPACE_OK, SPACE_NEAR, SPACE_BELOW };
    struct space_info {
        space_state state     = SPACE_UNKNOWN;
        uint64_t    capacity  = 0;
        uint64_t    available = 0;
        uint64_t    reserve   = 0; // the floor: guard_floor(capacity)
        uint64_t    want      = 0; // headroom above the floor the tier wants (room left to its limit, else guard_abs)
    };
    // SPACE_BELOW: writes are skipped now; SPACE_NEAR: the floor will stop writes before the tier reaches its limit
    space_info space_check() const;

    // the free space writes leave on a filesystem of this capacity, and the rule as text for logs
    uint64_t    guard_floor(uint64_t capacity) const;
    std::string guard_rule() const;

    // create the directory (mkdir -p), check that it is writable and index it; on failure `err` says why
    bool open(const std::string & dir, const std::string & key, size_t limit_bytes, std::string & err);

    bool enabled() const { return !dir.empty(); }

    size_t size() const;
    size_t n_match() const;

    // write one prompt atomically; skipped (returns false) under the free-space guard, when the entry alone
    // exceeds the limit, or when a matching entry already contains this prompt (returns true, nothing written).
    // matching entries that are a prefix of the new prompt are superseded and removed once it is on disk.
    // a prompt with media chunks is passed as `prompt` (its text tokens in `tokens` are then not used)
    bool write(const llama_tokens & tokens,
               const std::vector<uint8_t> & main,
               const std::vector<uint8_t> & drft,
               const std::list<common_prompt_checkpoint> & checkpoints,
               const std::vector<uint8_t> & spec = {},
               const std::vector<float> & lora_scales = {},
               size_t ram_budget = SIZE_MAX,
               const server_tokens * prompt = nullptr,
               int32_t loop_passes = 0);

    // read a matching entry; a file that fails to parse or to verify is deleted
    bool read(std::list<server_prompt_disk_entry>::iterator it, server_prompt_disk_record & out, size_t ram_budget = SIZE_MAX);

    void remove(std::list<server_prompt_disk_entry>::iterator it);

    // delete an entry file. Freeing a multi-GB file takes tens of ms, so with unlink_later set the file is only renamed
    // here (to a .pc-*.tmp name: never indexed, cleaned at the next start if a crash leaves it) and deleted over there.
    void dispose(const std::string & file);
    std::function<void(const std::string &)> unlink_later; // null = delete at once
    std::function<void()>                    unlink_wait;  // block until every file handed over is gone

    // --- write split (the async layer below runs the middle step on a background thread) ---
    // prepare_write and commit_write touch the index and run on the owner's thread; write_file reads nothing but its
    // arguments, so it is safe on any thread. write() is these three steps back to back.
    struct write_plan {
        std::string  file;          // final name (renamed into place once complete)
        std::string  tmp;           // temp name the data is written to
        std::string  key;           // copy of the tier's key, so write_file needs no tier state
        uint64_t     key_hash = 0;
        uint64_t     total    = 0;  // bytes of the finished file
        llama_tokens stored;        // the tokens as written (serialized chunks for a prompt with media)
        llama_tokens idx;           // the tokens as indexed (cells)
        std::shared_ptr<const server_tokens> media;
        int32_t      loop_passes = 0;
        std::vector<int64_t> ckpt_n_tokens; // saved checkpoint positions, for the index
        bool         async = false; // counted in inflight_bytes until commit_write
        size_t       n_checkpoints = 0; // for the log line
        std::vector<std::string> doomed; // async: least recently used files the synchronous path would have removed to make room
    };
    enum class write_prep { DONE, FAILED, READY }; // DONE: already on disk (write() returns true), nothing to do

    // checks, makes room under the limit and names the files; READY fills `plan`. async: the bytes are added to
    // inflight_bytes (written to disk soon but not in the index) so room and free-space checks count them, and the
    // victims are only marked (see `doomed`).
    write_prep prepare_write(const llama_tokens & tokens,
                             const std::vector<uint8_t> & main,
                             const std::vector<uint8_t> & drft,
                             const std::list<common_prompt_checkpoint> & checkpoints,
                             const std::vector<uint8_t> & spec,
                             const std::vector<float> & lora_scales,
                             size_t ram_budget, const server_tokens * prompt, int32_t loop_passes,
                             bool async, write_plan & plan);

    // write the temp file and rename it into place. pace(n) is called after each chunk of at most 4 MiB (rate
    // limit); aborting() true = stop and remove the temp file. Either may be empty.
    static bool write_file(const write_plan & plan,
                           const std::vector<uint8_t> & main,
                           const std::vector<uint8_t> & drft,
                           const std::list<common_prompt_checkpoint> & checkpoints,
                           const std::vector<uint8_t> & spec,
                           const std::vector<float> & lora_scales,
                           const std::function<void(size_t)> & pace = nullptr,
                           const std::function<bool()> & aborting = nullptr);

    // index the finished file (ok) or release the plan's accounting (!ok); removes superseded prefixes
    bool commit_write(const write_plan & plan, bool ok, int64_t elapsed_us);

    // bytes of writes prepared with async = true that commit_write has not seen yet
    uint64_t inflight_bytes = 0;
    // files an in-flight async write will remove at its commit: the least recently used ones, chosen at submit time exactly
    // as the synchronous path chooses. They stay readable until then (a restore, i.e. touch(), takes the mark off: the entry
    // is in use again), but a new spill no longer counts them as "already on disk".
    std::set<std::string> doomed;

    // mark an entry as just used: it moves to the end of the eviction order and its age restarts
    void touch(std::list<server_prompt_disk_entry>::iterator it);

    // drop index entries whose file is gone, pick up files written by other processes, then evict the least recently used entries until the directory fits the limit
    void enforce_limit();

private:
    uint64_t seq = 0;

    int64_t guard_t_warn      = 0; // time of the last guard warning (clock_us_fn)
    size_t  guard_skips_warn  = 0; // n_guard_skips at the last guard warning

    int64_t clock_us() const;

    bool parse_header(const std::string & file, server_prompt_disk_entry & e, bool & bad) const;
    void scan(bool initial);
    void expire();
    bool guard_allows(uint64_t need, uint64_t inflight = 0);
};

// Async spill over the disk tier (--cache-disk-async / --no-cache-disk-async, default on when the disk tier is enabled;
// LLAMA_CACHE_DISK_ASYNC=0/1 overrides). Owner-thread rules: spill, poll, settle_for, drain and shutdown run on the
// thread that owns the tier's index (the server's main loop).
//
//   spill     an evicted entry's buffers are moved into a bounded queue; one writer thread streams them to a temp
//             file (rate limited, paused while a synchronous read runs) and renames it into place; the owner indexes
//             the file at its next poll(). Queue full = the write is done synchronously, as without the layer.
//   settle_for a load whose best hit is still queued waits for that one write (moved to the front, no rate limit).
//
// An entry is in exactly one place at any time: RAM state -> queue (moved, not copied) -> file + index entry. The queue
// holds the only copy of an evicted entry until its file is renamed in, so shutdown finishes the queue first.
struct server_prompt_disk_async {
    struct config {
        bool     timing      = false;           // LLAMA_CACHE_DISK_TIMING: log every blocking disk op of the owner thread
        double   bytes_per_s = 0.0;             // spill rate limit, 0 = unlimited
        uint64_t queue_bytes = 4ull << 30;      // pending spill bytes the queue may hold
        uint64_t single_max  = 0;               // an empty queue still takes ONE entry up to this (the server: --cache-ram); 0 = strict cap
        bool     queue_explicit = false;        // LLAMA_CACHE_DISK_ASYNC_QUEUE_MIB was set: the server does not shrink it to cache-ram / 4
        // LLAMA_CACHE_DISK_ASYNC_FULL (T20-SAVEQ): what a save does when the queue is full. false = the older rule (write it
        // synchronously). true = a queue still below its cap takes one more entry over it (at most min(cap, single_max)
        // bytes more); only a full queue writes synchronously.
        bool     noblock        = false;
    };

    // read LLAMA_CACHE_DISK_ASYNC (off | 0 | 1 | on | spill: overrides default_enabled; prefetch is not built), _MBPS
    // (spill rate limit, MiB/s, 0 = unlimited), _QUEUE_MIB (pending spill bytes, default min(4096, cache-ram / 4)),
    // and _FULL (unset | 1 | soft = noblock; 0 | off = older full-queue rule). LLAMA_CACHE_DISK_TIMING sets timing.
    static bool config_from_env(config & c, bool default_enabled = false);

    struct spill_payload {
        std::vector<uint8_t>                main, drft, spec;
        std::list<common_prompt_checkpoint> checkpoints;
        std::vector<float>                  lora_scales;
    };

    explicit server_prompt_disk_async(server_prompt_disk_tier & tier, const config & cfg);
    ~server_prompt_disk_async();

    const config cfg;

    // tests only: called on the delete thread before a file is deleted
    std::function<void(const std::string &)> before_unlink;

    // tests only: called on the writer thread before a queued write starts (a replay holds the write until its own clock says it is done)
    std::function<void(const server_prompt_disk_tier::write_plan &)> before_write;
    // tests only: called (owner thread) before a synchronous fallback write (a test makes the disk slow with it)
    std::function<void()> before_sync_write;
    // tests only: called (owner thread) with the id of the queued write a load is about to wait for
    std::function<void(uint64_t)> on_wait_pending;

    // spill one evicted entry (buffers are moved from `p` when queued). Same result as server_prompt_disk_tier::write:
    // true = on disk or queued, false = skipped or failed. A prompt with media chunks is passed as `prompt` (its text
    // tokens in `tokens` are then not used).
    bool spill(llama_tokens && tokens, int32_t loop_passes, spill_payload && p, size_t ram_budget,
               const server_tokens * prompt = nullptr);

    // index the writes that finished since the last call
    void poll();

    // a pending write whose prompt would beat (f_keep_best, f_sim_best) for tokens_new is waited for and indexed, so the
    // disk scan that follows finds it. loop_mismatch(entry passes) = true: the entry is not usable for this request.
    template <class Tokens>
    void settle_for(const Tokens & tokens_new, float f_keep_best, float f_sim_best, int32_t n_ctx_max,
                    const std::function<bool(int32_t)> & loop_mismatch,
                    int64_t lcp_best = -1, float initial_keep = -2.0f, int64_t initial_lcp = -1);

    // wait for every pending write and index it (before a flush or a re-open)
    void drain();

    // drain, then stop the thread
    void shutdown();

    uint64_t pending_spill_bytes() const { return writer ? writer->pending_bytes() : 0; }
    size_t   pending_spill_jobs()  const { return writer ? writer->pending_jobs() : 0; }

    // the owner reads synchronously: counts as a read for the writer's read priority while it lives
    class sync_read_scope {
        std::atomic<int> * n;
    public:
        explicit sync_read_scope(std::atomic<int> * c) : n(c) { if (n) { ++*n; } }
        ~sync_read_scope() { if (n) { --*n; } }
        sync_read_scope(const sync_read_scope &) = delete;
        sync_read_scope & operator=(const sync_read_scope &) = delete;
    };
    sync_read_scope sync_read() { return sync_read_scope(&sync_reads); }

    // counters (owner thread, for logs and tests)
    uint64_t n_spill_async = 0, n_spill_sync_fallback = 0, n_spill_dup = 0, n_spill_failed = 0, n_spill_waited = 0;
    uint64_t n_spill_overshoot = 0; // entries the queue took over its cap (LLAMA_CACHE_DISK_ASYNC_FULL, default)
    uint64_t bytes_spill_async = 0;
    int64_t  us_spill_main = 0;   // owner-thread time spent in spill() (prepare + queueing, or the synchronous fallback)
    int64_t  us_spill_write = 0;  // writer-thread time of finished jobs
    int64_t  us_wait_pending = 0; // owner-thread time waiting in settle_for

    std::string summary() const;

private:
    using writer_t = pc_async::spill_writer<spill_payload, server_prompt_disk_tier::write_plan>;

    server_prompt_disk_tier & tier;
    std::unique_ptr<writer_t> writer;
    std::unique_ptr<pc_async::background_unlinker> unlinker;
    bool stopped = false;
    std::atomic<int> sync_reads{0};

    void commit(writer_t::result & r);
};

template <class Tokens>
void server_prompt_disk_async::settle_for(const Tokens & tokens_new, float f_keep_best, float f_sim_best, int32_t n_ctx_max,
                                          const std::function<bool(int32_t)> & loop_mismatch,
                                          int64_t lcp_best, float initial_keep, int64_t initial_lcp) {
    if (!writer || tokens_new.size() == 0) {
        return;
    }
    poll();
    uint64_t wait_id = 0;
    float    best_keep = f_keep_best;
    size_t   best_lcp  = lcp_best >= 0
        ? (size_t) lcp_best
        : (f_sim_best >= 0.0f ? (size_t) (f_sim_best * float(tokens_new.size()) + 0.5f) : 0);
    const float  init_keep = initial_keep > -1.5f ? initial_keep : f_keep_best;
    const size_t init_lcp  = initial_lcp >= 0 ? (size_t) initial_lcp : best_lcp;
    writer->for_each_pending([&](uint64_t id, const server_prompt_disk_tier::write_plan & plan, uint64_t) {
        const llama_tokens & toks = plan.idx;
        if (toks.empty() || (n_ctx_max > 0 && toks.size() > (size_t) n_ctx_max) || (loop_mismatch && loop_mismatch(plan.loop_passes))) {
            return;
        }
        const size_t lcp = server_prompt_disk_plan_lcp(toks, plan.media.get(), tokens_new);
        const float f_keep = float(lcp) / toks.size();
        if (server_prompt_cache_is_better_match(lcp, f_keep, best_lcp, best_keep, init_keep, init_lcp)) {
            best_keep = f_keep;
            best_lcp  = lcp;
            wait_id   = id;
        }
    });
    if (wait_id != 0) {
        if (on_wait_pending) {
            on_wait_pending(wait_id);
        }
        const int64_t t0 = ggml_time_us();
        writer->wait_expedited(wait_id); // the main loop is blocked: this job first, no rate limit
        us_wait_pending += ggml_time_us() - t0;
        n_spill_waited++;
        poll();
    }
}
