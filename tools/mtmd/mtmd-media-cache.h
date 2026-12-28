#pragma once

#include "mtmd-image.h"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// What is remembered of the pictures of earlier requests. A chat sends all its pictures again with every request.
//   shapes: the size of the picture and of its prepared pieces, no pixels, by the hash of the file. A picture that was
//           decoded once is not decoded again to find out how many tokens it takes; its pixels are made only if it has
//           to be encoded. The hash also says that the file is not damaged, so errors come as early as without it.
//   encoder output: of a whole batch, by the hash of each file, the piece of the picture and what the encoder reads beside
//           the pixels. Only the same batch gets it back, so it is what the encoder would give.
// The least recently used entry goes first. The caches belong to one mtmd_context, whose settings never change, so the
// settings are not part of the keys.

template <typename T>
struct mtmd_lru {
    using ptr = std::shared_ptr<const T>;

    struct stats {
        size_t   n_entries = 0;
        size_t   n_bytes   = 0;
        size_t   max_bytes = 0;
        uint64_t n_hit     = 0;
        uint64_t n_miss    = 0;
        uint64_t n_evicted = 0;
    };

    // 0 = off, drops everything
    void set_limit(size_t max_bytes) {
        std::lock_guard<std::mutex> lock(mu);
        st.max_bytes = max_bytes;
        shrink(max_bytes);
    }

    bool enabled() const {
        std::lock_guard<std::mutex> lock(mu);
        return st.max_bytes > 0;
    }

    bool has(const std::string & key) const {
        std::lock_guard<std::mutex> lock(mu);
        return index.count(key) > 0;
    }

    ptr get(const std::string & key) {
        std::lock_guard<std::mutex> lock(mu);
        const entry * e = touch(key);
        (e ? st.n_hit : st.n_miss)++;
        return e ? e->value : nullptr;
    }

    void put(const std::string & key, ptr value, size_t bytes) {
        std::lock_guard<std::mutex> lock(mu);
        if (bytes > st.max_bytes || touch(key) != nullptr) {
            return; // off, larger than the whole cache, or another request was first
        }
        shrink(st.max_bytes - bytes);
        st.n_bytes += bytes;
        lru.push_front({ key, bytes, std::move(value) });
        index[key] = lru.begin();
    }

    stats get_stats() const {
        std::lock_guard<std::mutex> lock(mu);
        stats res = st;
        res.n_entries = lru.size();
        return res;
    }

  private:
    struct entry {
        std::string key;
        size_t      bytes;
        ptr         value;
    };

    mutable std::mutex mu;
    std::list<entry> lru; // most recently used first
    std::unordered_map<std::string, typename std::list<entry>::iterator> index;
    stats st;

    const entry * touch(const std::string & key) {
        const auto it = index.find(key);
        if (it == index.end()) {
            return nullptr;
        }
        lru.splice(lru.begin(), lru, it->second);
        return &*it->second;
    }

    void shrink(size_t to) {
        while (st.n_bytes > to && !lru.empty()) {
            st.n_bytes -= lru.back().bytes;
            index.erase(lru.back().key);
            lru.pop_back();
            st.n_evicted++;
        }
    }
};

struct mtmd_media_shape {
    uint32_t nx = 0; // size of the picture as decoded
    uint32_t ny = 0;
    mtmd_image_preproc_out out; // all entries without pixels

    size_t n_bytes() const {
        return sizeof(*this) + out.entries.size() * sizeof(mtmd_image_f32) + 256; // key and list node
    }

    // size of the prepared pixels when they are made
    size_t n_pixel_bytes() const {
        size_t n = out.has_overview() ? out.overview.n_elements() : 0;
        for (const auto & e : out.entries) {
            n += e.n_elements();
        }
        return n * sizeof(float);
    }

    // the prepared picture without its pixels; src (may be null) makes them on demand: piece 0 = overview, 1.. = entries
    static mtmd_image_preproc_out strip(const mtmd_image_preproc_out & in, const std::shared_ptr<mtmd_pixel_source> & src) {
        mtmd_image_preproc_out res = in;
        res.overview = in.has_overview() ? in.overview.without_pixels(src, 0) : mtmd_image_f32();
        for (size_t i = 0; i < in.entries.size(); i++) {
            res.entries[i] = in.entries[i].without_pixels(src, (int) i + 1);
        }
        return res;
    }
};

struct mtmd_media_cache {
    static constexpr size_t SHAPES_MAX_BYTES = 1024 * 1024;

    mtmd_lru<mtmd_media_shape>   shapes;
    mtmd_lru<std::vector<float>> embds;
};
