#pragma once

// GLP (GGUF Layer Projection) v1-v4 control vector files: detection, validation and loading.
// A file that breaks a rule of the format is refused, it is never applied in part or in another mode.

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct common_control_vector_load_info;

struct common_glp_load_params {
    int32_t n_layer   = 0; // layers of the model without draft layers, <= 0 = not checked
    int32_t n_embd    = 0; // hidden size of the model
    int32_t n_streams = 1; // residual stream copies of the model

    bool  alpha_explicit = false; // false: use glp.alpha_default
    float alpha          = 1.0f;

    // 0-based, inclusive, < 0 = no limit
    int32_t layer_start = -1;
    int32_t layer_end   = -1;
};

struct common_glp_data {
    uint32_t    spec_version = 0;
    std::string hook_point;

    // PROJECT_POS for glp.clamp = relu
    enum llama_cvec_mode              mode              = LLAMA_CVEC_MODE_ADD;
    enum llama_cvec_stream_convention stream_convention = LLAMA_CVEC_STREAM_SINGLE;

    int32_t width    = 0;
    int32_t n_dir    = 0;
    int32_t n_layer  = 0;
    int32_t il_start = 0;
    int32_t il_end   = 0;
    int32_t n_active = 0; // layers that will be edited, 0 = the file is a no-op

    float alpha = 1.0f; // effective alpha before the direction and layer scales

    std::vector<float>   directions; // [n_layer][n_dir][width]
    std::vector<float>   probes;     // [n_layer][n_dir][width], empty = same as directions
    std::vector<float>   alphas;     // [n_layer][n_dir]
    std::vector<float>   biases;     // [n_layer][n_dir] including the clamp thresholds, empty = 0
    std::vector<uint8_t> layer_mask; // [n_layer]

    std::string content_sha256; // over all direction and probe bytes, computed
    std::string cache_salt;     // covers everything that changes the edited stream, for KV prefix cache keys

    std::vector<std::string> warnings;
};

// true if the file is a GGUF with at least one glp.* metadata key
bool common_glp_is_glp_file(const std::string & fname);

// Loads and validates one file. On failure returns false and sets err.
bool common_glp_load(
        const std::string & fname,
        const common_glp_load_params & params,
        common_glp_data & out,
        std::string & err);

// Loads the files of --control-vector / --control-vector-scaled when at least one of them is a GLP file.
// Several files are only accepted if all of them are additive, they are summed.
// The alpha members of params are ignored, the strength comes from each load info.
bool common_glp_load_set(
        const std::vector<common_control_vector_load_info> & infos,
        enum llama_cvec_mode native_mode,
        const common_glp_load_params & params,
        common_glp_data & out,
        std::string & err);

// Attaches the vector to the context (replaces the current one). Returns false if the context refuses it.
bool common_glp_apply(struct llama_context * ctx, const common_glp_data & data);

// Lower-case hex SHA-256
std::string common_glp_sha256(const void * data, size_t size);
