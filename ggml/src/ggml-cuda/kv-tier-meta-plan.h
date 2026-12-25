#pragma once

// Host-only sizing of the KV tier's Stage 2/3 per-record metadata (no CUDA types), shared by the allocator
// (kv_tier_meta_reserve in kv-tier-buf.cu), the budget estimate (ggml_backend_cuda_kv_tier_estimate_bytes) and the
// unit tests, so the capacity that is budgeted is the capacity that is allocated.

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Records the metadata buffer covers after a reserve for `need` records: unchanged when it already covers them,
// else x1.5 growth, at least 256 records, rounded up to 256 records, never above `records`.
static inline uint32_t ggml_kv_tier_meta_grow_cap(uint32_t cur_cap, uint32_t need, uint32_t records) {
    need = std::min(need, records);
    if (need <= cur_cap) {
        return cur_cap;
    }
    uint64_t cap = std::max<uint64_t>(need, uint64_t(cur_cap) + cur_cap / 2);
    cap = std::max<uint64_t>(cap, 256u);
    cap = ((cap + 255u) / 256u) * 256u;
    return uint32_t(std::min<uint64_t>(cap, records));
}

// Device bytes one metadata buffer of `cap` records takes (cudaMalloc is asked for at least 256 bytes).
static inline size_t ggml_kv_tier_meta_buf_bytes(size_t heads, size_t meta_head_bytes, uint32_t cap) {
    return std::max<size_t>(size_t(cap) * heads * meta_head_bytes, 256u);
}

struct ggml_kv_tier_meta_plan {
    uint32_t final_cap   = 0; // records covered after the plan
    size_t   final_bytes = 0; // bytes held after the plan (0 if nothing is held)
    size_t   new_bytes   = 0; // device bytes held after the plan that are not held now
    size_t   peak_bytes  = 0; // device bytes allocated beyond what is held now at the worst moment of the plan
};

// One layer's metadata plan. In Stage 1 (`in_stage1`) the cutover first reserves the Stage 1 high-water
// (`mapped`) and the next evaluate() grows it to `need`; during a growth the old and the new buffer coexist until
// the copy is done, so the peak counts both.
static inline ggml_kv_tier_meta_plan ggml_kv_tier_meta_plan_layer(
        size_t heads, size_t meta_head_bytes, uint32_t records,
        bool in_stage1, uint32_t cur_cap, uint32_t mapped, uint32_t need) {
    ggml_kv_tier_meta_plan p;
    if (meta_head_bytes == 0 || heads == 0 || records == 0) {
        return p;
    }
    const size_t held = (!in_stage1 && cur_cap > 0) ? ggml_kv_tier_meta_buf_bytes(heads, meta_head_bytes, cur_cap) : 0;
    if (in_stage1) {
        const uint32_t c1 = ggml_kv_tier_meta_grow_cap(0, std::max<uint32_t>(1u, mapped), records);
        const uint32_t c2 = ggml_kv_tier_meta_grow_cap(c1, need, records);
        const size_t   b1 = ggml_kv_tier_meta_buf_bytes(heads, meta_head_bytes, c1);
        const size_t   b2 = ggml_kv_tier_meta_buf_bytes(heads, meta_head_bytes, c2);
        p.final_cap   = c2;
        p.final_bytes = b2;
        p.new_bytes   = b2;
        p.peak_bytes  = (c2 > c1) ? (b1 + b2) : b1;
        return p;
    }
    const uint32_t c2 = ggml_kv_tier_meta_grow_cap(cur_cap, need, records);
    p.final_cap   = c2;
    p.final_bytes = c2 > 0 ? ggml_kv_tier_meta_buf_bytes(heads, meta_head_bytes, c2) : 0;
    if (c2 > cur_cap) {
        p.new_bytes  = p.final_bytes > held ? (p.final_bytes - held) : 0;
        p.peak_bytes = p.final_bytes; // the old buffer stays until the copy is done
    }
    return p;
}
