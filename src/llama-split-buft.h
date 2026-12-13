#pragma once

#include "ggml-backend.h"

#include <cstring>

// fork: CUDA buffer types whose bodies are split: an authoritative pinned host master plus card slots.
// QSA sealed bodies come in two names: "CUDA_QSA_Resident_" (GGML_CUDA_QSA_RESIDENT_CLOCK=0) and "CUDA_QSA_Clock_"
// (the CLOCK pool, the default). A snapshot of their bytes belongs in RAM, not in a second card window.
// Meta buffer types wrapping one or more split simple buffer types are unwrapped cleanly.
static inline bool llama_buft_is_qsa_split_simple(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr && (strncmp(name, "CUDA_QSA_Resident_", 18) == 0 || strncmp(name, "CUDA_QSA_Clock_", 15) == 0);
}

static inline bool llama_buft_is_lsa_strip_simple(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr && strncmp(name, "CUDA_LSA_Strip_", 15) == 0;
}

static inline bool llama_buft_is_lsa_page_simple(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr && strncmp(name, "CUDA_LSA_Page_", 14) == 0;
}

static inline bool llama_buft_is_qsa_split(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const size_t n = ggml_backend_meta_buft_n_bufts(buft);
    if (n > 0) {
        for (size_t i = 0; i < n; ++i) {
            if (llama_buft_is_qsa_split_simple(ggml_backend_meta_buft_simple_buft(buft, i))) {
                return true;
            }
        }
        return false;
    }
    return llama_buft_is_qsa_split_simple(buft);
}

static inline bool llama_buft_is_lsa_strip(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const size_t n = ggml_backend_meta_buft_n_bufts(buft);
    if (n > 0) {
        for (size_t i = 0; i < n; ++i) {
            if (llama_buft_is_lsa_strip_simple(ggml_backend_meta_buft_simple_buft(buft, i))) {
                return true;
            }
        }
        return false;
    }
    return llama_buft_is_lsa_strip_simple(buft);
}

static inline bool llama_buft_is_lsa_page(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const size_t n = ggml_backend_meta_buft_n_bufts(buft);
    if (n > 0) {
        for (size_t i = 0; i < n; ++i) {
            if (llama_buft_is_lsa_page_simple(ggml_backend_meta_buft_simple_buft(buft, i))) {
                return true;
            }
        }
        return false;
    }
    return llama_buft_is_lsa_page_simple(buft);
}

// The QSA bodies above plus the LLAMA_LSA_RESIDENT strip/page pools: their memory breakdown is the card share
// (slots + meta) plus the host master.
static inline bool llama_buft_is_split_body(ggml_backend_buffer_type_t buft) {
    return llama_buft_is_qsa_split(buft) || llama_buft_is_lsa_strip(buft) || llama_buft_is_lsa_page(buft);
}

// Dynamic Tiered KV Cache (v0.9): unified 3-stage VMM buffer ("CUDA_KV_Tier_*").
// Starts in Stage 1 full-VRAM (0 host RAM) and cuts over dynamically to Stage 2/3 (hot VRAM slots + pinned host).
// Meta buffer types wrapping one or more tiered simple buffer types are unwrapped cleanly.
static inline bool llama_buft_is_kv_tier_simple(ggml_backend_buffer_type_t buft) {
    const char * name = buft ? ggml_backend_buft_name(buft) : nullptr;
    return name != nullptr && strncmp(name, "CUDA_KV_Tier_", 13) == 0;
}

static inline bool llama_buft_is_kv_tier(ggml_backend_buffer_type_t buft) {
    if (!buft) {
        return false;
    }
    const size_t n = ggml_backend_meta_buft_n_bufts(buft);
    if (n > 0) {
        for (size_t i = 0; i < n; ++i) {
            if (llama_buft_is_kv_tier_simple(ggml_backend_meta_buft_simple_buft(buft, i))) {
                return true;
            }
        }
        return false;
    }
    return llama_buft_is_kv_tier_simple(buft);
}
