#pragma once

// [VTIER] a victim store for the hot-expert RAM tier in the memory of a second card that the model does not use.
//
// Experts the RAM tier evicts are copied to the store (demotion); a later read of such an expert copies it back from the
// store instead of reading the drive (promotion). The store is exclusive with the RAM tier: an expert loaded back into a
// RAM tier slot leaves the store. It lives outside the llama context and outside ggml: the card is reached through the
// Vulkan loader (dlopen("libvulkan.so.1"), buffers and vkCmdCopyBuffer only, no shaders), so the model still sees one GPU.
// It is a cache: dropping it at any time only turns its hits back into drive reads.
//
// Environment (off unless LLAMA_MOE_VTIER is set):
//   LLAMA_MOE_VTIER=<device>        Vulkan device: index, or a case-insensitive part of its name ("RX 580"), or "host"
//                                   (plain RAM: tests only)
//   LLAMA_MOE_VTIER_MIB=N           store size (default 7168); capped to the card's free memory minus the margin
//   LLAMA_MOE_VTIER_MARGIN_MIB=N    card memory left free (VK_EXT_memory_budget; default 512)
//   LLAMA_MOE_VTIER_ICD=<json>      Vulkan driver manifest to load (VK_DRIVER_FILES / VK_ICD_FILENAMES for this process),
//                                   for a process whose environment names another vendor's driver only
//   LLAMA_MOE_VTIER_STAGING=N       staging buffers per direction (default 8)
//   LLAMA_MOE_VTIER_SIGNALS=0|1     SIGUSR2 drops the store and frees the card's memory, SIGUSR1 takes it again (default 1)
//   LLAMA_MOE_VTIER_YIELD=0|1       drop a demotion while a promotion is running (promotions first; default 0)
//   LLAMA_MOE_VTIER_DEMOTE_MBPS=N   cap demotions at N MB/s (default 0 = no cap)
//   LLAMA_MOE_VTIER_DEMOTE_EVICTS=N RAM tier: demote an expert from its Nth eviction on (default 1 = every eviction)
//   LLAMA_MOE_VTIER_DEMOTE_SCORE=S  RAM tier: demote only experts whose admission score is >= S (default 0)
//   LLAMA_MOE_VTIER_MAX_USED_MIB=N  do not take the store when the card already has more than N MiB in use (default 0 = off)
//   LLAMA_MOE_VTIER_FILL=0|1        RAM tier: while a store class has free slots every victim goes in, the filters apply
//                                   once it is full (default 0)
//   LLAMA_MOE_VTIER_ADMIT_FREQ=0|1  RAM tier: a full store takes a victim only when it was missed more often than the
//                                   entry it would push out (miss counts per entry, halved as they age; default 0)
//   LLAMA_MOE_VTIER_KEEP=0|1        RAM tier: inclusive store, a hit keeps its copy (a later eviction then costs no copy;
//                                   default 0 = exclusive, a hit moves the expert back to RAM)
//   LLAMA_MOE_VTIER_DEMOTE_SITES=M  RAM tier: bit s set = victims of site s may be demoted (1 decode miss, 6 B1 piece,
//                                   7 B1 admission; default 0xff)
//   LLAMA_MOE_VTIER_EVICTS_COMPAT=0|1 RAM tier: count a CLOCK victim twice for _DEMOTE_EVICTS (default 1,
//                                   the counting the measurements used)
//   LLAMA_MOE_VTIER_TRACE=<file>    RAM tier: write the tier's events for scripts/moe-vtier-replay.py (works without a store)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_moe_vtier_stats {
    uint64_t puts          = 0; // experts demoted into the store
    uint64_t put_bytes     = 0;
    uint64_t put_dup       = 0; // demotions of an expert the store already held (no copy)
    uint64_t put_skipped   = 0; // demotions dropped: every staging buffer busy, or the store released
    uint64_t put_filtered  = 0; // demotions the caller did not offer (LLAMA_MOE_VTIER_DEMOTE_EVICTS / _SCORE)
    uint64_t put_yield     = 0; // demotions dropped because a promotion was running (LLAMA_MOE_VTIER_YIELD)
    uint64_t put_rate      = 0; // demotions dropped by the rate cap (LLAMA_MOE_VTIER_DEMOTE_MBPS)
    uint64_t evicted       = 0; // store entries overwritten by newer demotions (LRU)
    uint64_t lookups       = 0; // reads that asked the store
    uint64_t hits          = 0; // reads served by the store
    uint64_t hit_bytes     = 0;
    uint64_t taken         = 0; // hits that moved the expert back to the RAM tier (entry freed)
    uint64_t erased        = 0; // entries dropped because the RAM tier holds the expert again
    uint64_t errors        = 0; // device copies that failed (the read went to the drive)
    uint64_t releases      = 0; // the store was dropped on demand
    double   promote_s     = 0; // wall time of promotions (copy back + wait)
    size_t   capacity      = 0; // bytes of slots
    size_t   resident      = 0; // bytes of slots holding an expert
    size_t   entries       = 0;
    bool     active        = false;
};

class llama_moe_vtier {
public:
    // class_slot_bytes[c]: slot size of size class c (the RAM tier's pools); class_weight[c]: share of the store
    // returns nullptr when LLAMA_MOE_VTIER is unset/off or no memory could be taken (logged)
    static std::unique_ptr<llama_moe_vtier> from_env(const std::vector<size_t> & class_slot_bytes,
                                                      const std::vector<size_t> & class_weight);
    // explicit form (tests): device as in LLAMA_MOE_VTIER, budget in bytes
    static std::unique_ptr<llama_moe_vtier> create(const char * device, size_t budget_bytes,
                                                    const std::vector<size_t> & class_slot_bytes,
                                                    const std::vector<size_t> & class_weight, bool signals = false);
    ~llama_moe_vtier();

    // demote: copy n bytes of src into the store under key. Does not block on the card: false when no staging buffer
    // is free or the store is released (the expert is then simply not kept). src may be reused when it returns.
    bool put(uint32_t cls, uint64_t key, const void * src, size_t n);
    // promote: copy [off, off + n) of key's bytes into dst; true = served. take: the entry is freed after the copy
    // (the caller now holds the expert elsewhere), else it stays and becomes the most recently used.
    bool get(uint64_t key, size_t off, size_t n, void * dst, bool take);
    bool contains(uint64_t key) const;
    // the class is full: key = the entry a demotion into it would push out (least recently used, not being copied)
    bool victim(uint32_t cls, uint64_t & key) const;
    void erase(uint64_t key);   // the RAM tier holds the expert again
    void note_filtered();       // the caller chose not to demote an evicted expert (stats)
    void clear();               // drop every entry, keep the memory

    void release();             // drop the store and give the card's memory back (waits for copies in flight)
    bool reacquire();           // take the memory again after release()
    bool active() const;

    llama_moe_vtier_stats stats() const;
    void print_stats(const char * tag) const;

    struct impl;
private:
    explicit llama_moe_vtier(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};
