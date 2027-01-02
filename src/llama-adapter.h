#pragma once

#include "llama.h"
#include "llama-ext.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_ubatch;

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;
    ggml_tensor * tensor_t_for(int il) const;
    ggml_tensor * tensor_bias_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

    bool apply_ex(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t n_dir,
            int32_t il_start,
            int32_t il_end,
            enum llama_cvec_mode mode,
            float scale);

    // Per-layer, per-direction control vector, see llama_cvec_glp_params. nullptr clears the current one.
    bool apply_glp(const llama_model & model, const llama_cvec_glp_params * params);

    uint64_t get_version() const { return version; }

    uint32_t get_n_nodes() const;

    // Helpers exposed for unit testing (used directly by apply_ex / apply_to).
    static int32_t orthonormalize_layer(
            const float * src,
            int32_t n_embd,
            int32_t n_dir,
            float scale,
            float * out_d,
            float * out_dt);

    static ggml_tensor * build_project_graph(
            ggml_context * ctx,
            ggml_tensor * cur,
            ggml_tensor * layer_dir,
            ggml_tensor * layer_dir_t,
            enum llama_cvec_mode mode);

    // layer_bias: [n_dir, 1] or nullptr
    // n_streams > 1: cur is [n_embd, n_streams, n_tokens]; it cannot be told from the shape when n_tokens == 1
    static ggml_tensor * build_project_graph(
            ggml_context * ctx,
            ggml_tensor * cur,
            ggml_tensor * layer_dir,
            ggml_tensor * layer_dir_t,
            enum llama_cvec_mode mode,
            ggml_tensor * layer_bias,
            enum llama_cvec_stream_convention stream_convention,
            int32_t n_streams);

    // out_t[i * n_dir + j] = alphas[j] * directions[j * width + i]
    static void scaled_transpose(
            const float * directions,
            const float * alphas,
            int32_t width,
            int32_t n_dir,
            float * out_t);

private:
    // layer_mask == nullptr: tensors for all layers except layer 0
    bool init(const llama_model & model, int32_t width, int32_t n_dir, enum llama_cvec_mode mode, const uint8_t * layer_mask, bool with_bias);

    void deactivate();

    int32_t layer_start = -1;
    int32_t layer_end   = -1;
    int32_t n_dir       = 1;
    enum llama_cvec_mode mode = LLAMA_CVEC_MODE_ADD;
    float   scale       = 1.0f;
    uint64_t version    = 0;

    bool    is_glp      = false; // the tensors were made by apply_glp
    int32_t n_streams   = 1;
    enum llama_cvec_stream_convention stream_convention = LLAMA_CVEC_STREAM_PER_STREAM;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors;   // per layer: [n_embd] (ADD) or [n_embd, n_dir] (PROJECT)
    std::vector<ggml_tensor *> tensors_t; // per layer: [n_dir, n_embd] scaled transpose (PROJECT only)
    std::vector<ggml_tensor *> tensors_bias; // per layer: [n_dir, 1] (apply_glp with biases only)
    std::vector<uint8_t>       layer_active; // non-zero data present for layer il
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

// which rows the control vector acts on
enum llama_cvec_rows_mode : int8_t {
    LLAMA_CVEC_ROWS_ALL  = 0, // every row (also: no limit set, or no vector loaded)
    LLAMA_CVEC_ROWS_NONE = 1, // no row of this ubatch: the graph has no node of the vector
    LLAMA_CVEC_ROWS_SOME = 2, // chosen per row, by a graph input
};

struct llama_adapter_cvec_rows {
    bool limited = false; // false: the vector acts on every row
    std::vector<llama_cvec_row_range> ranges;

    bool steers(llama_seq_id seq_id, llama_pos pos) const;

    enum llama_cvec_rows_mode mode_of(const llama_ubatch & ubatch) const;
};

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;

    // self-draft: the A matrices of attn_q / attn_k / attn_v read one activation and are rows of one tensor, `a` is a view
    // of it that starts at row a_row
    ggml_tensor * a_stack = nullptr;
    int64_t       a_row   = 0;

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b) : a(a), b(b) {}
};

// metadata of a self-draft suffix adapter (llama-selfdraft.h)
struct llama_adapter_selfdraft {
    int32_t     mask_token_id = -1; // -1 = not a self-draft adapter
    int32_t     width         = 0;  // mask rows the adapter was trained with, 0 = unknown
    int32_t     rank          = 0;
    std::string mode;               // "onepass", "twopass" or empty
};

// Normalize and validate adapter.lora.alpha metadata.
// Returns 0.0f (rank fallback: effective scale = user_scale) when missing or 0.0f (setting *out_zero_fallback = true).
// Throws std::runtime_error on negative or non-finite values.
float llama_adapter_resolve_lora_alpha(float raw_alpha, bool has_key, bool * out_zero_fallback = nullptr);

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    llama_adapter_selfdraft selfdraft;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);
    bool has_weight(const ggml_tensor * w) const;

    uint32_t get_n_nodes() const {
        return ab_map.size() * 6u; // a, b, scale, add, 2 x mul_mat
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;
