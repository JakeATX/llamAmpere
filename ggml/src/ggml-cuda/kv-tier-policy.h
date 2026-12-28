#pragma once

// Pure rules of the Dynamic Tiered KV cache (no CUDA calls), shared by the kernels and host code of kv-tier-buf.cu and by the CPU unit tests.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#    define GGML_KV_TIER_HD __host__ __device__
#else
#    define GGML_KV_TIER_HD
#endif

// A unit that finds the stage full stays at table = -1, so every further row or head that selects it in the same resolve routes it again. Only the first one counts.
GGML_KV_TIER_HD static inline bool ggml_kv_tier_overflow_is_new(uint32_t last_epoch, uint32_t epoch) {
    return last_epoch != epoch;
}

// Units the resolves read from the host master: copied to a hot slot, copied to the stage, or read in place because the stage was full.
GGML_KV_TIER_HD static inline uint64_t ggml_kv_tier_demand_misses(uint64_t hot_pcie, uint64_t staged_pcie, uint64_t stage_overflow) {
    return hot_pcie + staged_pcie + stage_overflow;
}
