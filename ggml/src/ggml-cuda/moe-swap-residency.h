#pragma once
// Swap-pool residency snapshot for the swap planner (GGML_MOE_SWAP_RESIDENCY_SCAN, default off).
// Pure host logic, no CUDA: tests/test-moe-swap-residency.cpp checks it against the per-candidate map lookup.
//
// The planner asks, for every candidate (table, expert), whether that expert already sits in the table's swap pool.
// The base answer is one hash lookup per candidate: pool.map.count({table tensor, expert}). The scan walks each pool's
// map once and marks resident[table.count_offset + expert] for every entry whose tensor's table swaps into that pool.
// count_offset ranges are disjoint per table (offset += n_expert), so the marks index the experts uniquely and the scan
// answers exactly what the lookup answers.

#include <cstddef>
#include <cstdint>
#include <vector>

// Marks the entries of one pool. Tables: map from tensor key to a table with .swap_pool (pool pointer), .count_offset,
// .desc.n_expert. Entries whose tensor has no table, whose table swaps into another pool, or whose expert is outside
// the table are skipped (the lookup never asks for them). Returns false if a mark would fall outside resident
// (count offsets inconsistent with n): the caller must not use the scan then.
template <typename Pool, typename Tables>
static bool moe_swap_residency_mark(std::vector<uint8_t> & resident, const Pool * pool, const Tables & tables) {
    const size_t n = resident.size();
    for (const auto & item : pool->map) {
        const auto found = tables.find(item.first.tensor);
        if (found == tables.end()) {
            continue;
        }
        const auto & table = found->second;
        if (table.swap_pool != pool || item.first.expert < 0 || item.first.expert >= table.desc.n_expert) {
            continue;
        }
        if (table.count_offset >= n || (size_t) item.first.expert >= n - table.count_offset) {
            return false;
        }
        resident[table.count_offset + (size_t) item.first.expert] = 1;
    }
    return true;
}
