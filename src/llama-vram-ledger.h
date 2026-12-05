#pragma once

// fork (ELASTICMEM): per-device VRAM ledger and unified give-back chain.

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

enum llama_vram_kind {
    LLAMA_VRAM_KV_OWNER  = 0, // KV records / index pools / window cells that must be backed
    LLAMA_VRAM_BORROWER  = 1, // gives memory back on request in priority order
    LLAMA_VRAM_TRANSIENT = 2, // CUDA pool + graph memory, held out of free_for_borrow
};

// Give-back order (cheapest first; matches pre-ledger elastic_kv_make_room order).
enum llama_vram_priority : int {
    LLAMA_VRAM_PRIO_DLOAN        = 10, // draft window loan -> floor
    LLAMA_VRAM_PRIO_PLOAN        = 20, // PLOAN kept bank pages -> 0
    LLAMA_VRAM_PRIO_KVTAIL       = 30, // KVTAIL tail slots -> boot size
    LLAMA_VRAM_PRIO_CACHELOAN    = 40, // CACHELOAN cache shrink -> boot size
    LLAMA_VRAM_PRIO_COMPUTE_ROWS    = 50, // dynamic ub prompt compute rows -> boot reserve
    LLAMA_VRAM_PRIO_LOAN_MAX        = 50, // ceiling for non-evicting give-backs (make_room_loan)
    LLAMA_VRAM_PRIO_TRANSIENT_GRAPH = 55, // between-graph CUDA graph reset (DESIGN 7.11, evicting pass only)
    LLAMA_VRAM_PRIO_TRANSIENT_POOL  = 56, // between-graph CUDA pool trim (after graph resets, evicting pass only)
    LLAMA_VRAM_PRIO_MOE_EVICT       = 60, // MoE cache eviction below boot size -> suspended
    LLAMA_VRAM_PRIO_ALL             = 100,
};

struct llama_vram_entry {
    std::string                   name;
    ggml_backend_dev_t            dev      = nullptr;
    llama_vram_kind               kind     = LLAMA_VRAM_BORROWER;
    int                           priority = 0;
    std::function<size_t()>       bytes;       // KV_OWNER: mapped; BORROWER: held; TRANSIENT: cur
    std::function<size_t()>       floor_bytes; // KV_OWNER: live need; BORROWER: floor; TRANSIENT: peak
    std::function<size_t(size_t)> give_back;   // BORROWER give-back, or TRANSIENT trim (DESIGN 7.11, between graphs only)
};

struct llama_vram_dev_stats {
    ggml_backend_dev_t dev             = nullptr;
    size_t             dev_free        = 0;
    size_t             dev_total       = 0;
    size_t             kv_mapped       = 0;
    size_t             kv_live_need    = 0;
    size_t             reclaimable_own = 0;
    size_t             transient_cur   = 0;
    size_t             transient_peak  = 0;
    size_t             free_for_borrow = 0;
};

class llama_vram_ledger {
public:
    void     add_device(ggml_backend_dev_t dev);
    uint64_t add_entry(llama_vram_entry entry);
    void     remove_entry(uint64_t id);

    struct reclaimable_entry { std::string name; size_t reclaimable = 0; };

    // Walk BORROWERs of `dev` (priority <= max_priority) until progress >= bytes (max(dev_free - free0, sum(freed))).
    // When allow_transient_trim is true (paged MU elastic pool only) and max_priority > PRIO_LOAN_MAX, also trims
    // eligible LLAMA_VRAM_TRANSIENT holders (priority <= max_priority) if an allocator holds memory.
    bool                           make_room(ggml_backend_dev_t dev, size_t bytes, const char * why,
            int max_priority = LLAMA_VRAM_PRIO_ALL, bool allow_transient_trim = false);
    std::vector<reclaimable_entry> reclaimable_borrowers(ggml_backend_dev_t dev, int max_priority = LLAMA_VRAM_PRIO_ALL) const;
    size_t               free_for_borrow(ggml_backend_dev_t dev) const;
    size_t               transient_peak(ggml_backend_dev_t dev, size_t * cur_out = nullptr) const;
    llama_vram_dev_stats stats(ggml_backend_dev_t dev) const;
    void                 log_summary(const char * tag, ggml_log_level level = GGML_LOG_LEVEL_DEBUG) const;

    static size_t dev_free(ggml_backend_dev_t dev);
    static size_t keep_margin_bytes();

private:
    struct item { uint64_t id = 0; llama_vram_entry entry; };
    struct device_section { ggml_backend_dev_t dev = nullptr; std::vector<item> entries; };

    device_section *       find_device(ggml_backend_dev_t dev);
    const device_section * find_device(ggml_backend_dev_t dev) const;
    size_t                 transient_peak_of(const device_section & sec, size_t * cur_out = nullptr) const;

    std::vector<device_section> devices;
    uint64_t                    next_id = 1;
};
