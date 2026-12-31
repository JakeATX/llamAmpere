// Switch rule of the compact sparse SJ-KVaRN flash attention for the 16 query head / 2 KV head shape. Plain C++, no CUDA.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

// the shape is read from the op's tensors (Q->ne[2], K->ne[2]); the rest of the kernel's eligibility still applies
static inline bool sj_compact_q16_shape(const int64_t heads_q, const int64_t heads_kv) {
    return heads_q == 16 && heads_kv == 2;
}

// GGML_CUDA_Q4_SJKVARN_COMPACT, _PACKED, _FAST_GATHER and GATHER_COAL: 0 = off, 1 = on, 2 = the switch's own check mode.
// A set variable decides (0, off and empty turn it off). Unset: on for the 16/2 shape, off otherwise and under
// LLAMA_DEFAULTS=legacy. NOT shown to be within rounding on a model that did not set these before: KL-NEEDED.
static inline int sj_compact_q16_switch(const char * env, const bool q16_shape, const bool legacy) {
    if (env == nullptr) {
        return q16_shape && !legacy ? 1 : 0;
    }
    return strcmp(env, "2") == 0 ? 2 : atoi(env) != 0 ? 1 : 0;
}
