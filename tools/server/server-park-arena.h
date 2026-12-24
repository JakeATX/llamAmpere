#pragma once

// [PARK] MEGAK3-PARK offset allocator for the slot park pool (server-park.h): first fit over one contiguous arena,
// free ranges coalesced on release. No memory of its own: the pool owns the (pinned) bytes, this only hands out offsets.
// Header-only and free of llama/ggml types so tests/test-server-park.cpp can check it on its own.

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>

struct server_park_arena {
    static constexpr size_t ALIGN = 4096; // page-aligned spans: DMA engines and memcpy both like it

    static size_t round_up(size_t n) {
        return n > SIZE_MAX - (ALIGN - 1) ? 0 : (n + ALIGN - 1) / ALIGN * ALIGN;
    }

    void reset(size_t cap) {
        free_.clear();
        cap_  = cap / ALIGN * ALIGN;
        used_ = 0;
        if (cap_ > 0) {
            free_[0] = cap_;
        }
    }

    // n bytes (rounded up to ALIGN); false = no free range is large enough (the caller evicts and retries)
    bool alloc(size_t n, size_t & off) {
        const size_t need = round_up(n == 0 ? 1 : n);
        if (need == 0 || need > cap_) {
            return false;
        }
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second >= need) {
                off = it->first;
                const size_t rest = it->second - need;
                free_.erase(it);
                if (rest > 0) {
                    free_[off + need] = rest;
                }
                used_ += need;
                return true;
            }
        }
        return false;
    }

    // give back a span from alloc(off, n) with the same n
    void release(size_t off, size_t n) {
        const size_t len = round_up(n == 0 ? 1 : n);
        if (len == 0) {
            return;
        }
        used_ -= len < used_ ? len : used_;
        auto next = free_.lower_bound(off);
        size_t start = off;
        size_t size  = len;
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) {
                start = prev->first;
                size += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && off + len == next->first) {
            size += next->second;
            free_.erase(next);
        }
        free_[start] = size;
    }

    size_t capacity() const { return cap_; }
    size_t used()     const { return used_; }
    size_t n_free_ranges() const { return free_.size(); }

    size_t largest_free() const {
        size_t m = 0;
        for (const auto & f : free_) {
            m = f.second > m ? f.second : m;
        }
        return m;
    }

private:
    std::map<size_t, size_t> free_; // offset -> length, non-adjacent
    size_t cap_  = 0;
    size_t used_ = 0;
};
