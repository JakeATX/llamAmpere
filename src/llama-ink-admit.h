#pragma once

// [INKSTREAM] admit a MoE model to the prompt expert streamer by tensor structure (LLAMA_MOE_STREAM_ANY=1, off by
// default). Pure: ggml only, so tests/test-moe-stream-admit.cpp calls it without a model. The families the streamer
// already knows do not come through here.

#include "ggml.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

// the expert tensors of one MoE layer, by role (gate_up, gate, up, down); nullptr = the layer has no such tensor
using llama_ink_admit_layer = std::array<const ggml_tensor *, 4>;

static inline bool llama_ink_admit_enabled(const char * env, bool legacy) {
    return !legacy && env != nullptr && atoi(env) != 0;
}

// a model admitted by structure is left to Nano's layer-major prompt path when that one takes it: never both
static inline bool llama_ink_admit_owns_prompt(bool by_structure, bool nano_b1) {
    return by_structure && !nano_b1;
}

struct llama_ink_admit_rows_in {
    bool     auto_rows      = false; // auto -ub with the dynamic ladder on (not typed, not --no-ub-auto, not LLAMA_UBDEFAULT=0)
    bool     plain_context  = false; // GPU layers, default context type, causal, no embeddings, no pooling, no KV stream arena
    bool     cache_on       = false; // an expert cache is asked for: the streamer borrows from it
    bool     nano_b1        = false;
    uint32_t rows           = 0;     // prompt rows the fit used
    uint32_t ceiling_env    = 0;     // LLAMA_UB_CEILING, 0 = unset
    bool     ceiling_bad    = false; // LLAMA_UB_CEILING set to something that is not a positive number
    uint32_t typed_batch    = 0;     // -b the user typed, 0 = none
};

// The prompt rows to raise an admitted model to, 0 = leave them. Only auto rows of 512 or less are raised.
static inline uint32_t llama_ink_admit_rows(const llama_ink_admit_rows_in & in) {
    if (!in.auto_rows || !in.plain_context || !in.cache_on || in.nano_b1 || in.ceiling_bad || in.rows > 512) {
        return 0;
    }
    uint32_t top = 2048;
    if (in.ceiling_env > 0 && in.ceiling_env < top) {
        top = in.ceiling_env;
    }
    if (in.typed_batch > 0 && in.typed_batch < top) {
        top = in.typed_batch;
    }
    return top > in.rows ? top : 0;
}

// layers: the trunk layers, by index. is_host(t): t is a weight in host memory the streamer can upload.
// supported(il, role, t): the card can run the expert product of layer il with this tensor.
// Admitted: one GPU, no bucket splits, at least two layers with all experts in host memory (a layer with experts on the
// card is left to the normal path), one expert count over all of them, and every tensor supported. Types, shapes and roles
// may differ between layers and roles: the streamer slot has the size of the largest layer.
// Returns nullptr when admitted, else why not.
template <typename F, typename S>
static inline const char * llama_ink_admit_refusal(const std::vector<llama_ink_admit_layer> & layers, F is_host,
        S supported, int n_gpu, bool bucket_splits) {
    if (n_gpu != 1) {
        return "needs exactly one GPU";
    }
    if (bucket_splits) {
        return "bucket-split experts";
    }
    int64_t n_expert = 0;
    int     n_host   = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & layer = layers[il];
        bool any  = false;
        bool host = true;
        for (const ggml_tensor * t : layer) {
            if (t != nullptr) {
                any  = true;
                host = host && is_host(t);
            }
        }
        if (!any || !host) {
            continue;
        }
        n_host++;
        for (size_t r = 0; r < layer.size(); ++r) {
            const ggml_tensor * t = layer[r];
            if (t == nullptr) {
                continue;
            }
            const char * name = ggml_type_name(t->type);
            if (strncmp(name, "tq", 2) == 0 || strncmp(name, "turbo", 5) == 0) {
                return "expert type is converted on upload";
            }
            if (n_expert == 0) {
                n_expert = t->ne[2];
            }
            if (t->ne[2] != n_expert || t->ne[3] != 1) {
                return "expert counts differ";
            }
            if (!supported(il, r, t)) {
                return "the card cannot run an expert type";
            }
        }
    }
    return n_host >= 2 ? nullptr : "fewer than two layers with their experts in host memory";
}
