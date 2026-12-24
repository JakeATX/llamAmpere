#pragma once

// [PARK] MEGAK3-PARK: park a whole conversation (target + draft KV, recurrent/hybrid state, speculative blob,
// checkpoints) in ONE pinned host pool and bring it back on the next request of that conversation.
//
// Off by default. LLAMA_SERVER_PARK_MIB=N (N > 0) turns it on with an N MiB pool (8192 = the 8 GiB reference
// pool); unset or 0 = off and the server is unchanged. It needs the RAM prompt cache (--cache-ram != 0): an entry
// the pool evicts (LRU) is demoted into that cache, so nothing that the flag-off server would have kept is lost.
// With replicas each one gets N / replicas.
//
// When a slot parks (the server policy):
//   A. a new request takes a slot that holds another conversation (slots full / LRU pick): the slot's state goes
//      to the pool instead of the pageable RAM prompt cache;
//   B. the unified KV pool is full mid-decode (try_clear_idle_slots): the least recently used idle slot parks
//      before it is cleared, instead of being purged (LLAMA_SERVER_PARK_IDLE=0 keeps the old purge).
// A parked conversation comes back when a request's prompt shares the same prefix rule as a RAM cache hit
// (f_keep >= 0.25 and better than what the slot holds); the pool is searched before the RAM cache.
//
// The copies are the existing state serializer (llama_state_seq_get/set_data_ext) writing straight into the
// pinned pool: on CUDA the batched tensor get/set become cudaMemcpyAsync DMA from page-locked memory, with no
// cudaHostRegister of a pageable buffer per save and no bounce copy. No new kernels.

#include "server-park-arena.h"
#include "server-task.h"

#include "ggml-backend.h"

#include <cstdint>
#include <list>
#include <string>
#include <vector>

// LLAMA_SERVER_PARK_MIB (default 0 = off)
int32_t server_park_env_mib();
// LLAMA_SERVER_PARK_IDLE (default 1): policy B above, only while the pool is on
bool server_park_idle_enabled();
// LLAMA_SERVER_PARK_CKPT_MIB: host bytes the parked entries' context checkpoints may hold (they move with the
// conversation as pageable vectors, outside the pinned span); default = half the pool. The least recently used
// entries leave (to the RAM cache) while it is exceeded. 27B at 100K: 2,115 MiB state + 1,097 MiB checkpoints.
int32_t server_park_ckpt_env_mib(int32_t pool_mib);

struct server_park_entry {
    server_prompt prompt;            // tokens (media as placeholders), checkpoints (moved, not copied), lora, loop passes
    std::vector<uint8_t> spec;       // speculative per-slot blob (small)
    size_t off     = 0;              // span in the pool: target state, then draft state
    size_t n_tgt   = 0;
    size_t n_dft   = 0;
    int64_t t_kv_nonempty_us = 0;    // ELASTICMEM conversation age, as the RAM cache carries it
    int32_t n_prompt_prev    = 0;
    int64_t t_parked_us      = 0;
    uint64_t uid             = 0;
    size_t  n_ckpt           = 0;    // checkpoint bytes this entry holds (host vectors, outside the pinned span)

    size_t n_span() const { return n_tgt + n_dft; }
};

struct server_park_pool {
    server_park_pool() = default;
    ~server_park_pool();
    server_park_pool(const server_park_pool &) = delete;
    server_park_pool & operator=(const server_park_pool &) = delete;

    // allocate `bytes` of pinned host memory through a GPU device's host buffer type (a plain CPU buffer when there
    // is none: CPU builds, GGML_CUDA_NO_PINNED); halves the request down to 256 MiB if the allocation fails
    bool init(size_t bytes);

    bool     enabled() const { return base != nullptr; }
    uint8_t * at(size_t off) { return base + off; }
    size_t   capacity() const { return arena.capacity(); }

    // a span of n bytes; false when even an empty pool could not hold it (the caller then evicts or gives up)
    bool take(size_t n, size_t & off) { return arena.alloc(n, off); }
    void give(const server_park_entry & e) { arena.release(e.off, e.n_span()); }

    // remove an entry and give its span back
    std::list<server_park_entry>::iterator erase(std::list<server_park_entry>::iterator it);

    // add a filled entry (bookkeeping of the checkpoint bytes)
    void push(server_park_entry && e);

    // the least recently parked/used entry (front, skipping protect_uid) leaves the pool: into the RAM prompt cache
    // when it takes it, else dropped. Returns false when no entry can leave.
    bool evict_front(server_prompt_cache * cache);
    // one entry leaves the pool the same way (demoted into the RAM prompt cache, else dropped)
    void evict(server_prompt_cache * cache, std::list<server_park_entry>::iterator it);

    // every entry into the RAM prompt cache (before a disk flush / sleep)
    void demote_all(server_prompt_cache * cache);

    std::list<server_park_entry> entries; // front = least recently used
    ggml_backend_buffer_t buf  = nullptr;
    uint8_t *             base = nullptr;
    bool                  pinned = false;
    std::string           buft_name;
    server_park_arena     arena;
    uint64_t              next_uid = 0;
    size_t                ckpt_bytes = 0; // sum of n_ckpt over entries
    size_t                ckpt_cap   = 0; // LLAMA_SERVER_PARK_CKPT_MIB
    uint64_t              protect_uid = 0; // an entry being restored: never evicted or superseded meanwhile

    // counters (logged; /metrics reads them)
    uint64_t n_park = 0, n_unpark = 0, n_demote = 0, n_drop = 0, n_fallback = 0, n_idle_park = 0;
    double   ms_park_total = 0.0, ms_unpark_total = 0.0;
};
