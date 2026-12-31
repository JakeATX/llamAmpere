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
// A set variable decides. Unset: on for the 16/2 shape, off otherwise and under LLAMA_DEFAULTS=legacy; the other three
// follow the shape only while _COMPACT itself is unset. NOT shown to be within rounding on a model that did not set these before: KL-NEEDED.
static inline int sj_compact_q16_switch(const char * env, const bool q16_shape, const bool legacy) {
    if (env == nullptr) {
        return q16_shape && !legacy ? 1 : 0;
    }
    return strcmp(env, "2") == 0 ? 2 : atoi(env) != 0 ? 1 : 0;
}

// PACKED and FAST_GATHER. compact_env is GGML_CUDA_Q4_SJKVARN_COMPACT.
static inline int sj_compact_q16_sub_switch(const char * env, const char * compact_env, const bool q16_shape, const bool legacy) {
    return sj_compact_q16_switch(env, q16_shape && compact_env == nullptr, legacy);
}

static inline int sj_compact_q16_coal_switch(const char * env, const char * compact_env, const bool q16_shape, const bool legacy) {
    if (env == nullptr) {
        return sj_compact_q16_sub_switch(env, compact_env, q16_shape, legacy);
    }
    return *env == '\0' || strcmp(env, "0") == 0 || strcmp(env, "off") == 0 ? 0 : strcmp(env, "2") == 0 ? 2 : 1;
}

// GGML_CUDA_ROUTERGATE leaves the router alone when GGML_CUDA_Q4P_MOEG may fuse the shared-expert gate (shexp_env =
// GGML_CUDA_SHEXP_GATE): the fused launch computes that gate itself and would leave the queued one unconsumed.
static inline bool routergate_yields_to_moeg(const int moeg_mode, const char * shexp_env) {
    return moeg_mode != 0 && (shexp_env == nullptr || atoi(shexp_env) != 0); // as q4p_moeg_shexp_gate_env reads it
}
