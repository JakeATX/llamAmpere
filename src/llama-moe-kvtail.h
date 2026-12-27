#pragma once

// fork (ING-S1, LLAMA_MOE_KVTAIL=1, off by default): slot accounting for the MoE expert cache slots that live on the
// VRAM of the unwritten KV tail (small cards: 8ink / 10ink / 12ink with LLAMA_ELASTIC_KV=1).
//
// With elastic KV the record pages past the live context are unmapped and the CACHELOAN refill sizes the expert cache
// from the free VRAM, so part of the cache sits on room the KV will want back. Without this file the KV gets it back by
// rebuilding the whole cache (suspend, resize, upload every kept expert again). Here the slots above a floor are "tail
// slots": the banks stay where they are (a VMM buffer, same views, same graphs) and
//   - give back: the highest live slots of each group are retired (their experts fall back to the host copies, which
//     the cache always has) and their bank pages are unmapped, BEFORE the KV maps its pages;
//   - take again: after the context was cut, retired slots are mapped again (zero pages) and enter the cache empty;
//     the misses fill them.
// A group's banks hold n_slots expert slots followed by n_pad slots (zero, staging, spare) that always stay mapped. The
// live slots are a prefix [0, n_live) of each bank, n_floor <= n_live <= n_slots. This header is pure (no ggml, no
// device): it decides the live counts and the page ranges; llama-moe-cache.cpp applies them.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct llama_moe_kvtail_group {
    int32_t n_slots = 0; // expert slots of each bank
    int32_t n_pad   = 0; // slots after them, always mapped
    int32_t n_floor = 0; // live slots never go below this
    int32_t n_live  = 0;
    // each bank of the group: offset in the device buffer and bytes of one slot
    std::vector<std::pair<size_t, size_t>> banks;
    // optional extra padding bytes past the bank (e.g. MATRIX_ROW_PADDING) that kernels or init_tensor may touch
    std::vector<size_t> bank_pad;
};

struct llama_moe_kvtail {
    size_t page = 0; // mapping granularity of the device buffer; 0 = not armed
    std::vector<llama_moe_kvtail_group> groups;

    bool armed() const { return page > 0; }
    void clear() { page = 0; groups.clear(); }

    std::vector<int32_t> live() const {
        std::vector<int32_t> res(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            res[ig] = groups[ig].n_live;
        }
        return res;
    }

    // the byte ranges that must be mapped when group ig has live[ig] live slots: the live prefix and the pad slots of
    // every bank
    void ranges(const std::vector<int32_t> & live, std::vector<size_t> & off, std::vector<size_t> & len) const {
        off.clear();
        len.clear();
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const llama_moe_kvtail_group & g = groups[ig];
            for (size_t ib = 0; ib < g.banks.size(); ++ib) {
                const auto & b = g.banks[ib];
                const size_t pad = ib < g.bank_pad.size() ? g.bank_pad[ib] : 0;
                if (live[ig] > 0) {
                    off.push_back(b.first);
                    len.push_back((size_t) live[ig]*b.second + std::min(pad, b.second));
                }
                if (g.n_pad > 0) {
                    off.push_back(b.first + (size_t) g.n_slots*b.second);
                    len.push_back((size_t) g.n_pad*b.second + pad);
                }
            }
        }
    }

    // bytes mapped for these live counts: the pages that intersect ranges(), each counted once (banks share pages)
    size_t mapped(const std::vector<int32_t> & live) const {
        std::vector<size_t> off, len;
        ranges(live, off, len);
        std::vector<std::pair<size_t, size_t>> pages; // [first, last]
        for (size_t i = 0; i < off.size(); ++i) {
            if (len[i] > 0) {
                pages.push_back({ off[i]/page, (off[i] + len[i] - 1)/page });
            }
        }
        std::sort(pages.begin(), pages.end());
        size_t n = 0;
        size_t next = 0; // first page not counted yet
        for (const auto & p : pages) {
            const size_t first = std::max(p.first, next);
            if (p.second + 1 > first) {
                n   += p.second + 1 - first;
                next = p.second + 1;
            }
        }
        return n*page;
    }

    size_t mapped() const { return mapped(live()); }

    // bytes that a give-back can still free, and bytes that retired slots would take if all were mapped again
    size_t droppable() const {
        std::vector<int32_t> floor(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            floor[ig] = groups[ig].n_floor;
        }
        return armed() ? mapped() - mapped(floor) : 0;
    }

    size_t retired() const {
        std::vector<int32_t> all(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            all[ig] = groups[ig].n_slots;
        }
        return armed() ? mapped(all) - mapped() : 0;
    }

    // live counts at step t of T: every group moves the same share of its own range [lo, hi] (t = 0: lo, t = T: hi)
    static int32_t at(int32_t lo, int32_t hi, int64_t t, int64_t T) {
        return T > 0 ? lo + (int32_t) (((int64_t) (hi - lo)*t)/T) : lo;
    }

    // give back: the live counts with the fewest retired slots that free at least `bytes` (whole pages). Every group
    // gives the same share of its droppable slots. Returns false when even the floor frees less; `out` is then the floor.
    bool plan_drop(size_t bytes, std::vector<int32_t> & out) const {
        out = live();
        if (!armed() || bytes == 0) {
            return armed();
        }
        const size_t now = mapped(out);
        int64_t T = 0;
        for (const auto & g : groups) {
            T = std::max<int64_t>(T, g.n_live - g.n_floor);
        }
        auto counts = [&](int64_t t) { // t slots off the widest group, the same share off the others
            std::vector<int32_t> c(groups.size());
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                c[ig] = at(groups[ig].n_floor, groups[ig].n_live, T - t, T);
            }
            return c;
        };
        if (now - mapped(counts(T)) < bytes) {
            out = counts(T);
            return false;
        }
        int64_t lo = 0, hi = T; // freed(lo) < bytes <= freed(hi); freed is monotone in t
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo)/2;
            if (now - mapped(counts(mid)) >= bytes) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        out = counts(hi);
        return true;
    }

    // take again: the live counts with the most slots revived that map at most `bytes` more (whole pages)
    void plan_grow(size_t bytes, std::vector<int32_t> & out) const {
        out = live();
        if (!armed()) {
            return;
        }
        const size_t now = mapped(out);
        int64_t T = 0;
        for (const auto & g : groups) {
            T = std::max<int64_t>(T, g.n_slots - g.n_live);
        }
        auto counts = [&](int64_t t) {
            std::vector<int32_t> c(groups.size());
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                c[ig] = at(groups[ig].n_live, groups[ig].n_slots, t, T);
            }
            return c;
        };
        int64_t lo = 0, hi = T + 1; // added(lo) <= bytes < added(hi); added is monotone in t
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo)/2;
            if (mapped(counts(mid)) - now <= bytes) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out = counts(lo);
    }

    // before the resume of a suspended cache (a whole-cache loan to a prompt): the give-back skips a suspended cache, so
    // the KV may have mapped records on the VRAM the tail slots had, and the resume maps every live slot again. When the
    // live slots no longer fit `free`, the live counts that map at most `free - margin` (as far as the floor allows), so
    // the resume maps what is left instead of failing on the whole. Returns false (`out` = live) when they fit, or when
    // nothing can be retired.
    bool plan_resume_fit(size_t free, size_t margin, std::vector<int32_t> & out) const {
        out = live();
        if (!armed()) {
            return false;
        }
        const size_t now = mapped(out);
        if (now <= free) {
            return false;
        }
        const size_t avail = free > margin ? free - margin : 0;
        plan_drop(now - avail, out);
        return out != live();
    }

    void set_live(const std::vector<int32_t> & live) {
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].n_live = std::min(groups[ig].n_slots, std::max(groups[ig].n_floor, live[ig]));
        }
    }
};

// whether a grown cache loan is still grown after the resume fit retired tail slots: the slots above the boot size are
// the tail, so a fit that reached the floor leaves no more than the boot size live, and the loan must not be handled as
// grown afterwards. A loan that was not grown stays not grown.
static inline bool llama_moe_kvtail_still_grown(bool grown, size_t live_bytes, size_t boot_bytes) {
    return grown && live_bytes > boot_bytes;
}

struct llama_moe_kvtail_fit_result {
    bool   over    = false; // the live slots did not fit the free VRAM: the fit ran
    size_t live    = 0;     // bytes the live slots took before the fit
    size_t free    = 0;     // the free VRAM it was measured against
    size_t retired = 0;     // bytes the resume maps less
};

// the step before the resume of a suspended cache (prompt_buffers_resize): the give-back skips a suspended cache, so a
// long prompt may have mapped KV records on the VRAM the tail slots had. When the tail is armed, the loan was the whole
// cache (not partial) and the live slots no longer fit the free VRAM, retire tail slots down to free - margin
// (kvtail_fit_suspended), and update the loan's grown state from the size left (`grown`, published by the caller as
// ink_loan_grown). Otherwise nothing changes. C is llama_moe_cache (or a test stand-in); free_fn reads the free VRAM, only
// when the fit can apply.
template <typename C, typename F>
static inline llama_moe_kvtail_fit_result llama_moe_kvtail_fit_before_resume(C & cache, F && free_fn, size_t margin,
        size_t boot_bytes, bool & grown) {
    llama_moe_kvtail_fit_result res;
    if (!cache.kvtail_armed() || !cache.suspended() || cache.partial()) {
        return res;
    }
    res.free = free_fn();
    res.live = cache.kvtail_live_bytes();
    if (res.live <= res.free) {
        return res;
    }
    res.over    = true;
    res.retired = cache.kvtail_fit_suspended(res.free, margin);
    grown       = llama_moe_kvtail_still_grown(grown, cache.size(), boot_bytes);
    return res;
}

// The slot list operations of a give-back / take-again, on the cache's LRU (moe_cache_lru in llama-moe-cache.cpp; a
// template so the CPU test can run them on a stand-in). L has: prev, next, head[], tail[], list_of (per slot, -1 while
// retired), key_of, slot_map, empty, n_filled, n_dead, key_layer(), key_expert().

// retire slot s: its expert (if any) reads as not cached from now on, and the slot leaves its class list, so it is
// never a victim and never filled until it is revived
template <typename L>
static inline void llama_moe_kvtail_retire(L & lru, int32_t s) {
    if (lru.list_of[s] < 0) {
        return;
    }
    const int32_t key = lru.key_of[s];
    if (key >= 0) {
        lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = lru.empty;
        lru.key_of[s] = -1;
        lru.n_filled--;
    }
    const int c = lru.list_of[s];
    if (lru.prev[s] >= 0) {
        lru.next[lru.prev[s]] = lru.next[s];
    } else {
        lru.head[c] = lru.next[s];
    }
    if (lru.next[s] >= 0) {
        lru.prev[lru.next[s]] = lru.prev[s];
    } else {
        lru.tail[c] = lru.prev[s];
    }
    lru.prev[s]    = -1;
    lru.next[s]    = -1;
    lru.list_of[s] = -1;
    lru.n_dead++;
}

// revive a retired slot: empty, at the least recently used end of list 0 (where the victim search finds unused slots).
// Revive from the highest slot down so the lowest is taken first.
template <typename L>
static inline void llama_moe_kvtail_revive(L & lru, int32_t s) {
    if (lru.list_of[s] >= 0) {
        return;
    }
    lru.prev[s] = -1;
    lru.next[s] = lru.head[0];
    if (lru.head[0] >= 0) {
        lru.prev[lru.head[0]] = s;
    } else {
        lru.tail[0] = s;
    }
    lru.head[0]    = s;
    lru.list_of[s] = 0;
    lru.n_dead--;
}

// ---- fork (ING-S1c item 1, LLAMA_MOE_KVTAIL_HEADROOM=1): pure planning of a pre-armed tail (kvtail_prearm) ----

// Offsets of the tensors of one buffer laid out as the default allocator lays them out: in order, each at the running
// offset, padded to `align`. alloc_size[i] = 0 marks a tensor that takes no room (a view): offset left at 0.
// false: the total is past max_size (the allocator would split it into several buffers: no single offset space).
static inline bool llama_moe_kvtail_plan_offsets(const std::vector<size_t> & alloc_size, size_t align, size_t max_size,
                                                 std::vector<size_t> & off, size_t * total = nullptr) {
    off.assign(alloc_size.size(), 0);
    size_t o = 0;
    for (size_t i = 0; i < alloc_size.size(); ++i) {
        if (alloc_size[i] == 0) {
            continue;
        }
        off[i] = o;
        o += align > 0 ? (alloc_size[i] + align - 1)/align*align : alloc_size[i];
    }
    if (total) {
        *total = o;
    }
    return o <= max_size;
}

// The slot count a group gets from its share of a cache of `bytes`, as the cache's resize() counts it: the largest n in
// [min(n_min, n_slots), n_slots] whose bank bytes fit share = bytes * group_all / all_bytes (group_bytes(n) grows with n).
template <typename F>
static inline int32_t llama_moe_kvtail_count_slots(size_t bytes, size_t all_bytes, int32_t n_min, int32_t n_slots, F group_bytes) {
    if (n_slots <= 0 || all_bytes == 0) {
        return 0;
    }
    const size_t budget = (size_t) ((double) bytes*group_bytes(n_slots)/all_bytes);
    int32_t n = std::min(n_slots, n_min);
    while (n < n_slots && group_bytes(n + 1) <= budget) {
        n++;
    }
    return n;
}

// Before the slots [n_live, n_slots) are retired: the n_live best filled slots by `score` (lower = keep, as resize()
// keeps the experts victim() would take last) end up in [0, n_live). A kept expert above n_live moves into a slot below
// it that holds a dropped expert or none (map change only: the caller uploads nothing, the banks are not allocated yet
// and the resume uploads what key_of says). The moved-from slot is left empty in its list (the retire takes it out).
// Returns the experts moved. L: as llama_moe_kvtail_retire, plus move(slot, class).
template <typename L>
static inline int32_t llama_moe_kvtail_keep_best(L & lru, int32_t n_live, int32_t n_slots, const std::vector<double> & score) {
    std::vector<std::pair<double, int32_t>> f; // (score, slot)
    for (int32_t s = 0; s < n_slots; ++s) {
        if (lru.key_of[s] >= 0 && lru.list_of[s] >= 0) {
            f.push_back({ score[s], s });
        }
    }
    std::sort(f.begin(), f.end());
    std::vector<char> keep(n_slots, 0);
    for (size_t k = 0; k < f.size() && (int32_t) k < n_live; ++k) {
        keep[f[k].second] = 1;
    }
    std::vector<int32_t> donor; // slots below n_live whose expert is not kept (or empty), lowest first
    for (int32_t s = 0; s < n_live && s < n_slots; ++s) {
        if (!keep[s] && lru.list_of[s] >= 0) {
            donor.push_back(s);
        }
    }
    int32_t moved = 0;
    size_t  di    = 0;
    for (int32_t s = n_live; s < n_slots; ++s) {
        if (!keep[s] || di >= donor.size()) {
            continue;
        }
        const int32_t v   = donor[di++];
        const int32_t old = lru.key_of[v];
        if (old >= 0) {
            lru.slot_map[lru.key_layer(old)][lru.key_expert(old)] = lru.empty;
            lru.n_filled--;
        }
        const int32_t key = lru.key_of[s];
        lru.key_of[v] = key;
        lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = v;
        lru.move(v, lru.list_of[s]);
        lru.key_of[s] = -1; // n_filled unchanged: the expert moved
        moved++;
    }
    return moved;
}
