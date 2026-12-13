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
//  1. Pinned-host 4-slot async upload ring for per-step graph metadata inputs (tokens, pos,
//     embd/h, h_rows, attn_scale) via ggml_backend_tensor_set_async (works on both simple
//     GPU backends and Meta tensor-split backends with zero host cudaMemcpy sync).
//  2. Redundant synchronize() elision when the scheduler is already drained and no async
//     work is pending.
//  3. Coalesced single-fence speculative verify accept path with zero per-row synchronize()
//     overhead and pre-reserved scratch buffers while preserving exact bit/seed-identical
//     p/q and mode-biased sampling + RNG state.

LLAMA_API bool llama_spec_dev_accept_enabled();

struct LLAMA_API llama_spec_async_upload_ring {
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
    };

    slot     slots[N_SLOTS];
    int      cur_slot       = -1;
    uint64_t n_async_copies = 0;
    uint64_t n_sync_fallbacks = 0;

    llama_spec_async_upload_ring() = default;
    ~llama_spec_async_upload_ring();

    llama_spec_async_upload_ring(const llama_spec_async_upload_ring &) = delete;
    llama_spec_async_upload_ring & operator=(const llama_spec_async_upload_ring &) = delete;

    // Advance to the next ring slot, waiting only for that slot's 4-step-old events if pending.
    void begin_step(const std::vector<ggml_backend_t> & gpu_backends);

    // Stage `data` into the active pinned slot and issue ggml_backend_tensor_set_async if safe;
    // falls back transparently to ggml_backend_tensor_set otherwise.
    bool stage_and_upload(ggml_backend_sched_t sched, ggml_tensor * tensor, const void * data, size_t size);

    // Record completion events on all simple GPU backends after graph_compute_async.
    void record_step(const std::vector<ggml_backend_t> & gpu_backends);

    // Wait for all pending slots to finish (must be called before destroying backends or freeing ring).
    void flush_all();

private:
    bool ensure_slot_capacity(slot & s, ggml_backend_dev_t host_dev, size_t want_bytes);
    void wait_slot(slot & s);
    void free_slot(slot & s);
};

// Thread-local RAII scope binding an active async upload ring + scheduler during res->set_inputs().
struct LLAMA_API llama_spec_async_upload_scope {
    llama_spec_async_upload_ring * prev_ring  = nullptr;
    ggml_backend_sched_t           prev_sched = nullptr;

    llama_spec_async_upload_scope(llama_spec_async_upload_ring * ring, ggml_backend_sched_t sched);
    ~llama_spec_async_upload_scope();

    llama_spec_async_upload_scope(const llama_spec_async_upload_scope &) = delete;
    llama_spec_async_upload_scope & operator=(const llama_spec_async_upload_scope &) = delete;
};

// Upload a contiguous leaf input tensor at offset 0: uses the active thread-local async upload
// ring when LLAMA_SPEC_DEV_ACCEPT=1 is engaged inside set_inputs(), otherwise falls back directly
// to ggml_backend_tensor_set(tensor, data, 0, size).
LLAMA_API void llama_spec_tensor_set(ggml_tensor * tensor, const void * data, size_t size);
