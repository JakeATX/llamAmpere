#pragma once

// Host memory that all slots of a server share for their checkpoints (LLAMA_CKPT_MSG_TOTAL_MIB). Pure and header-only, tested in
// tests/test-prompt-cache-evict.cpp

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

// env: MiB, 0 = no shared limit. Unset: an eighth of the RAM (ram_total, 0 = unknown), at least 4 GiB and at most 4 GiB a slot;
// legacy: no shared limit. The cap per slot holds next to it. Returns bytes, 0 = no shared limit
inline size_t server_ckpt_total_cap(const char * env, bool legacy, uint64_t ram_total, size_t n_slots) {
    constexpr uint64_t GiB = 1ull << 30;
    if (env && *env) {
        return (size_t) std::clamp<long long>(atoll(env), 0LL, 1LL << 30) << 20;
    }
    return legacy ? 0 : (size_t) std::min(std::max(4*GiB, ram_total/8), 4*GiB*std::max<size_t>(n_slots, 1));
}
