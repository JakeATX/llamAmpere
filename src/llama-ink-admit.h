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

// layers: the trunk layers that have experts. is_host(t): t is a weight in host memory the streamer can upload.
// Admitted: one GPU, no bucket splits, at least two layers with all experts in host memory (a layer with experts on the
// card is left to the normal path), and those layers agree per role on presence, type and shape [ne0, ne1, n_expert].
// Returns nullptr when admitted, else why not.
template <typename F>
static inline const char * llama_ink_admit_refusal(const std::vector<llama_ink_admit_layer> & layers, F is_host,
        int n_gpu, bool bucket_splits) {
    if (n_gpu != 1) {
        return "needs exactly one GPU";
    }
    if (bucket_splits) {
        return "bucket-split experts";
    }
    const llama_ink_admit_layer * first = nullptr;
    int n_host = 0;
    for (const auto & layer : layers) {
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
        if (first == nullptr) {
            first = &layer;
        }
        for (size_t r = 0; r < layer.size(); ++r) {
            const ggml_tensor * t = layer[r];
            const ggml_tensor * f = (*first)[r];
            if ((t == nullptr) != (f == nullptr)) {
                return "layers differ in their expert tensors";
            }
            if (t == nullptr) {
                continue;
            }
            const char * name = ggml_type_name(t->type);
            if (strncmp(name, "tq", 2) == 0 || strncmp(name, "turbo", 5) == 0) {
                return "expert type is converted on upload";
            }
            if (t->type != f->type) {
                return "mixed expert types";
            }
            if (t->ne[0] != f->ne[0] || t->ne[1] != f->ne[1] || t->ne[2] != f->ne[2] || t->ne[3] != 1) {
                return "mixed expert shapes";
            }
        }
    }
    return n_host >= 2 ? nullptr : "fewer than two layers with their experts in host memory";
}
