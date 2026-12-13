#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// [DEVACCEPT] Opt-in device-side speculative accept & async next-round metadata upload
// (LLAMA_SPEC_DEV_ACCEPT=1, default OFF until gated).
//
// Targets host-late round-boundary stalls (Gaps B+C) on 1-card and 2-card (-sm tensor):
//  1. Pinned-host 4-slot async upload ring hooked into sched_copy_mtp_inputs for per-step
//     host->GPU/Meta input tensor copies (tokens, pos, embd/h, h_rows, out_ids, masks) via
//     ggml_backend_tensor_set_async (true DMA on simple GPU and Meta tensor-split backends
//     with zero driver staging sync).
//  2. Redundant synchronize() and sync_compute_peer() elision when the scheduler/peer is
//     already drained and no async work is pending.
//  3. Coalesced single-fence speculative verify accept path with narrow RAII sync_hold_guard
//     around sampling reads, preserving exact bit/seed-identical p/q and mode-biased sampling
//     and RNG state.

LLAMA_API bool llama_spec_dev_accept_enabled();

struct llama_spec_async_upload_ring {
    static constexpr int    N_SLOTS          = 4;
    static constexpr size_t INIT_SLOT_BYTES  = 256 * 1024;       // 256 KiB covers decode/verify metadata
    static constexpr size_t MAX_STAGE_BYTES  = 16 * 1024 * 1024; // cap pinned staging growth at 16 MiB
    static constexpr size_t ALIGN_BYTES      = 64;

    struct slot {
        ggml_backend_buffer_t              buf         = nullptr;
        ggml_backend_dev_t                 host_dev    = nullptr;
        size_t                             cap         = 0;
        size_t                             used        = 0;
        size_t                             need_grow   = 0;
        bool                               used_async  = false;
        bool                               pending     = false;
        std::vector<ggml_backend_t>        ev_backends;
        std::vector<ggml_backend_event_t>  events;
        std::vector<ggml_backend_t>        sync_backends;
        std::vector<ggml_backend_t>        tracked_gpus;
    };

    slot     slots[N_SLOTS];
    int      cur_slot         = -1;
    uint64_t n_async_copies   = 0;
    uint64_t n_sync_fallbacks = 0;

    llama_spec_async_upload_ring() = default;
    LLAMA_API ~llama_spec_async_upload_ring();

    llama_spec_async_upload_ring(const llama_spec_async_upload_ring &) = delete;
    llama_spec_async_upload_ring & operator=(const llama_spec_async_upload_ring &) = delete;

    // Advance to the next ring slot, waiting only for that slot's 4-step-old events if pending.
    LLAMA_API void begin_step(const std::vector<ggml_backend_t> & gpu_backends);

    // Stage host `src` into the active pinned slot and issue ggml_backend_tensor_set_async(backend, dst, ...)
    // if all backend/Meta/view/bounds preconditions hold. Returns true if handled asynchronously,
    // false to let the caller fall back to the default scheduler copy path.
    LLAMA_API bool stage_and_upload_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst);

    // Record completion events on all simple GPU backends after graph_compute_async.
    LLAMA_API void record_step(const std::vector<ggml_backend_t> & gpu_backends);

    // Wait for all pending slots to finish (must be called before destroying backends or freeing ring).
    LLAMA_API void flush_all();

private:
    bool ensure_slot_capacity(slot & s, ggml_backend_dev_t host_dev, size_t want_bytes);
    void wait_slot(slot & s);
    void free_slot(slot & s);
};
