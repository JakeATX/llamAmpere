#pragma once

// LLAMA_CACHE_RAM_FOLLOW=1 (default off, only with the automatic --cache-ram size): the limit of the RAM prompt cache
// follows the free host memory. Pure and header-only (no llama.h) so it is unit tested on its own.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace pc_ram {

// bytes that new entries may take: a fifth of what is free above the floor stays for later allocations
inline uint64_t room(uint64_t available, uint64_t floor) {
    const uint64_t spare = available > floor ? available - floor : 0;
    return spare - spare / 5;
}

// never under `base` (the size chosen at the start); above it half of the memory that is free above the floor, what the
// cache holds counted as free, but not more than `need` (one full slot more than there are slots; 0 = not known yet)
inline uint64_t limit(uint64_t base, uint64_t held, uint64_t available, uint64_t floor, uint64_t need) {
    const uint64_t spare = available > floor ? available - floor : 0;
    const uint64_t half  = held > UINT64_MAX - spare ? UINT64_MAX / 2 : (held + spare) / 2;
    return std::max(base, std::min(half, need));
}

} // namespace pc_ram
