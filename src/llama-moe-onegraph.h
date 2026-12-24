#pragma once

// fork (ONEGRAPH, backlog #101; LLAMA_MOE_ONEGRAPH=1, off by default): GPU-anchored decode lookups for the MoE cache.
// The decode graph looks the selected experts up in a device copy of the slot maps (ggml_moe_og_slots) instead of a
// host slot map, so the scheduler starts no split at the lookup and the host does not synchronize the compute stream
// per MoE layer. A host worker thread reads each lookup's ids from a pinned ring (doorbell), runs the cache's LRU plan
// and, on a miss, answers with the copies (registered host experts -> bank slots) and slot map changes, which the GPU
// carries out. The worker makes no CUDA call (it could block on a driver lock while the GPU waits for it).
// Protocol: ggml/include/ggml-moe-onegraph.h.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"
#include "llama-moe-og-exact.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// fork (NANOOG): default ON for Nano since the 12-19 gates; kill switch LLAMA_NANO_OG_AUTO=0 (was: LLAMA_NANO_OG_AUTO=1 opt-in): for the NemoChonk (Mistral 5 Nano) arch with host experts
// (--cpu-moe / -ot) the loader reads the model into anonymous memory (as -lm none) when it fits the free RAM, so the experts can
// be page-locked, and ONEGRAPH then defaults on. Otherwise nothing changes (mmap, regular lookups). An explicit -lm or
// LLAMA_MOE_ONEGRAPH always wins.
bool llama_moe_og_nano_auto_wanted(); // not LLAMA_NANO_OG_AUTO=0 and LLAMA_MOE_ONEGRAPH unset

struct llama_moe_og {
    // serve(rec, copies, upd, cs_slot): runs on the worker under mu. It plans the lookup and appends the copies of the missing
    // experts plus incremental (table_index, new_slot) updates. Returns 1 if it changed the slot maps, else 0.
    // cs_slot is non-null only when GGML_MOE_CPU_SPLIT=1 and rec.need != 0.
    using serve_fn        = std::function<int(const ggml_moe_og_rec & rec, std::vector<ggml_moe_og_copy> & copies,
                                              std::vector<std::pair<int32_t, int32_t>> & upd,
                                              ggml_moe_og_cs_slot * cs_slot)>;
    // verify_serve_fn (Section 9): verify-aware MTP multi-row planner under mu; may populate out_slots[] with
    // temporary staging slots [n_slots, n_slots + vstage_slots) without mutating slot maps.
    using verify_serve_fn = std::function<int(const ggml_moe_og_rec & rec, int32_t n_guaranteed,
                                              int32_t n_skip_prefix, bool is_replay,
                                              std::vector<ggml_moe_og_copy> & copies,
                                              std::vector<std::pair<int32_t, int32_t>> & upd,
                                              int32_t * out_slots, int32_t & has_out_slots,
                                              llama_moe_og_verify_stats * vstats)>;
    // snapshot(table): the current slot maps, [n_rows][n_expert], under mu
    using snapshot_fn     = std::function<void(int32_t * table)>;
    // ram_src(layer, proj, expert, bytes): resolves exact host source address for a RAM-tier fill under mu
    using ram_src_fn      = std::function<const void *(int32_t layer, int32_t proj, int32_t expert, size_t bytes)>;

    // LLAMA_MOE_ONEGRAPH=1; =2 is a diagnostic: the host experts are page-locked as for 1, but the lookups stay on
    // the regular path (separates the gain of the page-locked uploads from the GPU-side lookups). default_on applies
    // when the env var is unset or empty.
    static bool requested(bool default_on = false);
    static int  mode(bool default_on = false);
    static bool is_explicit();

    // false (with a warning): Windows has no commit room to page-lock these ranges
    static bool pin_room(const std::vector<std::pair<void *, size_t>> & pins);
    // nullptr-safe factory: returns nullptr (and logs why) if the device cannot run it
    // pins: the host expert ranges the GPU copies from (page-locked read-only and mapped here unless pre_pinned=true)
    // pf_k > 0 enables non-blocking async layer-ahead expert prefetch into bank tail slots
    // pre_pinned: caller already registered the host ranges portably and owns their lifetime past ~llama_moe_og()
    static llama_moe_og * create(ggml_backend_t main, ggml_backend_buffer_type_t buft, int32_t n_expert, int32_t n_rows,
                                 const std::vector<std::pair<void *, size_t>> & pins, serve_fn serve, snapshot_fn snapshot,
                                 int mode_val = llama_moe_og::mode(), int32_t pf_k = 0, int32_t pf_budget = 0,
                                 bool pre_pinned = false, bool enable_exact_pf = false, bool enable_idle_pf = false,
                                 bool enable_cpu_split = false);
    ~llama_moe_og();

    int active_mode() const { return mode_val; }
    bool prefetch_active() const { return pf_ring != nullptr && pf_k_val > 0; }
    bool idle_prefetch_active() const { return pf_ring != nullptr && pf_k_val > 0 && pf_ring->idle_mode != 0; }
    int32_t prefetch_k() const { return pf_k_val; }
    bool exact_pf_active() const { return exact_pf_on && ring_dev != nullptr && mode_val == 1; }
    bool exact_verify_active() const { return exact_pf_active() && vstage_slots > 0 && (bool) verify_serve; }
    bool cpu_split_active() const { return cs_ring != nullptr && mode_val == 1; }
    ggml_moe_og_cs_ring * cpu_split_ring() const { return cs_ring; }
    // Blocker #4: true only while worker is serving a GGML_MOE_OG_REC_EXACT request under mu.
    bool in_exact_serve() const { return cur_serve_exact; }

    // Configure verify-aware MTP multi-row admission callback and staging slot budget (Section 9).
    void set_verify_serve(int32_t n_vstage, verify_serve_fn fn);
    // Register per-layer projection bank geometry for complete copy coverage & source validation (Blocker #2/#3).
    // When !ram_tier, host_base is passed as a host virtual address and resolved via map_alias() (fail-closed).
    void set_layer_geoms(std::vector<llama_moe_og_layer_geom> geoms, bool lock_mu = true);
    void set_ram_src_resolver(ram_src_fn fn);
    void record_verify_commit(uint64_t rounds, uint64_t accepted_rows, uint64_t rejected_rows,
                              uint64_t reconciled_slots = 0, uint64_t reconciled_bytes = 0);
    void record_verify_unsupported(int32_t reason);
    bool has_error() const { return ring != nullptr && ggml_moe_og_load_acq(&ring->error) != 0; }
    bool get_exact_stats(ggml_moe_og_exact_stats & out) const;
    llama_moe_og_verify_stats get_verify_stats();
    ggml_tensor * dev_map() const { return map; }
    ggml_tensor * dev_ctrl() const { return ctrl; }

    // the lookup node of layer visit `layer` (map row `row`) for ids [n_ids]; x_latent is optional [K1, T] for CPU-split
    ggml_tensor * slots(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used,
            ggml_tensor * x_latent = nullptr) const;
    // ONEGRAPH CPU-split join node: splices host-computed outputs into GPU down output [K1, R, T]
    ggml_tensor * cpu_join(ggml_context * ctx, ggml_tensor * experts, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used) const;
    // non-blocking async layer-ahead prefetch submit node for predicted experts of `tgt_layer` (map row `tgt_row`)
    ggml_tensor * prefetch(ggml_context * ctx, ggml_tensor * pred_ids, int32_t tgt_row, int32_t tgt_layer, int32_t n_slots) const;
    // exact router-first overlapped miss copy (LLAMA_NANO_EXACT_PF=1): two-phase BEGIN (before mixer) and WAIT/WAIT_UP/WAIT_DOWN
    ggml_tensor * exact_begin(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used,
            ggml_tensor * down_bank = nullptr, ggml_tensor * up_bank = nullptr, ggml_tensor * gate_bank = nullptr, bool proj_pipe = false) const;
    ggml_tensor * exact_wait(ggml_context * ctx, ggml_tensor * begin_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, ggml_tensor * ids_keep = nullptr) const;
    ggml_tensor * exact_wait_up(ggml_context * ctx, ggml_tensor * begin_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, ggml_tensor * ids_keep = nullptr) const;
    ggml_tensor * exact_wait_down(ggml_context * ctx, ggml_tensor * up_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used) const;
    ggml_tensor * exact_verify(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t n_guaranteed = 1,
            ggml_tensor * down_bank = nullptr, ggml_tensor * up_bank = nullptr, ggml_tensor * gate_bank = nullptr,
            int32_t n_skip_prefix = 0, bool is_replay = false) const;

    // PFPRIOR: router-id -> bank-local expert id table for split hot/cold banks, I32 [n_route, n_rows] (-1 = not in this
    // row's bank). needs_remap[row] = 1: prefetch() on that row always goes through the table (router scores are n_route wide,
    // the map is n_expert wide). Without a table, prefetch() needs scores exactly n_expert wide (the old rule). false = no table.
    bool set_pf_remap(ggml_backend_buffer_type_t buft, int32_t n_route, const std::vector<int32_t> & table,
                      const std::vector<uint8_t> & needs_remap);
    // PFPRIOR: one line with the prefetch counters (submitted, copied, hits, demand misses, wasted copies)
    void pf_log_counters(const char * where) const;

    // pause/resume the async prefetch copy-stream worker around bank suspend/resize/resume
    void pf_pause();
    void pf_set_layers(const std::vector<ggml_moe_og_pf_layer> & layers, bool enable);

    // before every graph of the context: abort on a protocol error, upload the table if the maps changed, wake the worker
    void prepare();
    // after a graph's results are synchronized, before they are read: abort if a lookup of it timed out (see report_error)
    void check_result();
    // the compute stream is idle: wait until the worker served every published lookup and its uploads finished
    void quiesce();
    // the maps were changed outside the worker (the regular lookup path, resize, resume)
    void mark_dirty() { dirty = true; }

    std::mutex mu; // the cache's LRU and slot maps (worker vs. the regular paths)

    // counters for the log
    uint64_t n_visits = 0, n_evictions = 0, n_masked = 0, n_routes = 0; // protected by mu (masked = routes dropped by OG skip or staged by prefetch)
    std::atomic<uint64_t> n_records{0}, n_waits{0}, n_lag{0};

private:
    llama_moe_og() = default;
    void run();
    [[noreturn]] void report_error(uint64_t err);
    void * map_alias(uint64_t src, uint64_t bytes) const;

    struct og_alias {
        uintptr_t host_begin;
        uintptr_t host_end;
        uintptr_t dev_begin;
    };

    ggml_backend_t main_backend = nullptr;
    void (*unpin)(void *) = nullptr;
    void (*pf_bind)(void *, void *) = nullptr;
    void (*v2_unbind)(void *) = nullptr;
    void (*exact_sync)(ggml_backend_t) = nullptr;
    std::vector<void *> pinned; // release tokens; each token releases exactly one registration
    std::vector<og_alias> aliases; // sorted, immutable after create: the host worker maps copy sources
    ggml_context * ctx_dev = nullptr;
    ggml_backend_buffer_t buf_dev         = nullptr;
    ggml_backend_buffer_t buf_ring        = nullptr;
    ggml_backend_buffer_t buf_pf_ring     = nullptr;
    ggml_backend_buffer_t buf_exact_ext   = nullptr;
    ggml_backend_buffer_t buf_cs_ring     = nullptr;
    ggml_tensor * map             = nullptr; // I32 [n_expert, n_rows]
    ggml_tensor * ctrl            = nullptr; // ggml-moe-onegraph.h ctrl words
    ggml_tensor * pf_tags         = nullptr; // I64 [GGML_MOE_OG_PF_MAX_LAYERS * GGML_MOE_OG_PF_MAX_K]
    ggml_tensor * pf_stamp        = nullptr; // I64 [GGML_MOE_OG_PF_MAX_LAYERS]
    ggml_tensor * exact_stats_dev = nullptr; // I8  [sizeof(ggml_moe_og_exact_stats)] in GPU VRAM (read once at teardown)
    ggml_tensor * cs_layer_seq    = nullptr; // I64 [GGML_MOE_OG_PF_MAX_LAYERS] in GPU VRAM (CPU-split active seq per layer)
    ggml_context * ctx_remap = nullptr;          // PFPRIOR
    ggml_backend_buffer_t buf_remap = nullptr;   // PFPRIOR
    ggml_tensor * pf_remap = nullptr;            // PFPRIOR: I32 [n_route, n_rows]
    std::vector<uint8_t> pf_needs_remap;         // PFPRIOR: [n_rows]
    std::atomic<bool> pf_remap_logged{false};
    ggml_moe_og_ring        * ring        = nullptr;
    ggml_moe_og_ring        * ring_dev    = nullptr; // device address of the ring (may differ from ring on WDDM)
    ggml_moe_og_pf_ring     * pf_ring     = nullptr;
    ggml_moe_og_exact_ext   * exact_ext   = nullptr;
    ggml_moe_og_cs_ring     * cs_ring     = nullptr;
    bool exact_pf_on = false;
    bool cur_serve_exact = false;
    int32_t vstage_slots = 0;
    int32_t n_expert = 0, n_rows = 0, mode_val = 0;
    int32_t pf_k_val = 0, pf_budget_val = 0;
    int32_t timeout_ms = 10000;
    serve_fn        serve;
    verify_serve_fn verify_serve;
    snapshot_fn     snapshot;
    ram_src_fn      ram_src_resolver;
    llama_moe_og_verify_stats verify_stats;
    std::vector<llama_moe_og_layer_geom> layer_geoms; // protected by mu; updated on init/resize/resume
    struct fail_diag {
        uint64_t seq = 0;
        int32_t  layer = -1;
        int32_t  row = -1;
        int32_t  n_slots = 0;
        int32_t  n_ids = 0;
        int32_t  n_used = 0;
        int32_t  need = 0;
        int32_t  changed = 0;
        int32_t  reason = 0;
        size_t   n_copies = 0;
        size_t   n_raw_upd = 0;
        size_t   n_upd = 0;
        int32_t  bad_k = -1;
        int32_t  bad_v = 0;
        size_t   snap_diffs = 0;
        int32_t  ids[GGML_MOE_OG_RECORD_IDS] = {};
        int32_t  table_slots[GGML_MOE_OG_RECORD_IDS] = {};
        int32_t  snap_slots[GGML_MOE_OG_RECORD_IDS] = {};
    };
    std::vector<int32_t> table;       // the device table as the GPU has it (after the answered changes)
    std::vector<int32_t> check_table;
    std::vector<ggml_moe_og_copy> copies;
    std::vector<std::pair<int32_t, int32_t>> raw_upd, upd;
    fail_diag diag;
    std::atomic<bool> dirty{true};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> processed{0};
    std::atomic<int64_t>  active_until_us{0};
    std::mutex cv_mu;
    std::condition_variable cv;
    std::thread worker;
};
