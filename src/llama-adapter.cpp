#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <map>
#include <unordered_set>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }
    if ((size_t) il < layer_active.size() && !layer_active[il]) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::tensor_t_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors_t.size()) {
        return nullptr;
    }
    if ((size_t) il < layer_active.size() && !layer_active[il]) {
        return nullptr;
    }

    return tensors_t[il];
}

ggml_tensor * llama_adapter_cvec::tensor_bias_for(int il) const {
    if (tensor_for(il) == nullptr || (size_t) il >= tensors_bias.size()) {
        return nullptr;
    }

    return tensors_bias[il];
}

uint32_t llama_adapter_cvec::get_n_nodes() const {
    if (layer_start < 0 || layer_end < layer_start || tensors.empty()) {
        return 0;
    }
    uint32_t n_active = 0;
    for (size_t il = 0; il < tensors.size(); ++il) {
        if ((int32_t) il >= layer_start && (int32_t) il <= layer_end &&
                tensors[il] != nullptr &&
                (il >= layer_active.size() || layer_active[il])) {
            n_active++;
        }
    }
    // ADD uses 1-8 nodes/layer (up to 8 with stream-first permute); PROJECT/PROJECT_POS up to 24 nodes/layer
    // (stream reduction, bias, stream-first permute)
    return n_active * (mode == LLAMA_CVEC_MODE_ADD ? 8u : 24u);
}

ggml_tensor * llama_adapter_cvec::build_project_graph(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * layer_dir,
        ggml_tensor * layer_dir_t,
        enum llama_cvec_mode mode) {
    return build_project_graph(ctx, cur, layer_dir, layer_dir_t, mode, nullptr, LLAMA_CVEC_STREAM_PER_STREAM, 1);
}

ggml_tensor * llama_adapter_cvec::build_project_graph(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * layer_dir,
        ggml_tensor * layer_dir_t,
        enum llama_cvec_mode mode,
        ggml_tensor * layer_bias,
        enum llama_cvec_stream_convention stream_convention,
        int32_t n_streams) {
    GGML_ASSERT(layer_dir != nullptr && layer_dir_t != nullptr);

    // the projection runs in f32, a residual of another type is converted back at the end
    const ggml_type type_cur = cur->type;
    if (type_cur != GGML_TYPE_F32) {
        cur = ggml_cast(ctx, cur, GGML_TYPE_F32);
    }

    const int64_t ne0 = cur->ne[0];
    const int64_t ne1 = cur->ne[1];
    const int64_t ne2 = cur->ne[2];
    const int64_t ne3 = cur->ne[3];

    ggml_tensor * cur_c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur);

    // [width, n] -> [width, n]
    auto project = [&](ggml_tensor * x) {
        ggml_tensor * dots = ggml_mul_mat(ctx, layer_dir, x);
        if (layer_bias != nullptr) {
            dots = ggml_sub(ctx, dots, layer_bias);
        }
        if (mode == LLAMA_CVEC_MODE_PROJECT_POS) {
            dots = ggml_relu(ctx, dots);
        }
        return ggml_mul_mat(ctx, layer_dir_t, dots);
    };

    ggml_tensor * out = nullptr;

    if (n_streams <= 1 || stream_convention == LLAMA_CVEC_STREAM_PER_STREAM) {
        const bool flatten = (ne2 > 1 || ne3 > 1);
        ggml_tensor * x2d = flatten
            ? ggml_reshape_2d(ctx, cur_c, ne0, ne1 * ne2 * ne3)
            : cur_c;

        ggml_tensor * proj = project(x2d);
        if (flatten) {
            proj = ggml_reshape_4d(ctx, proj, ne0, ne1, ne2, ne3);
        }

        out = ggml_sub(ctx, cur, proj);
    } else {
        GGML_ASSERT(ne1 == n_streams && ne3 == 1 && "the residual must be [n_embd, n_streams, n_tokens]");

        switch (stream_convention) {
            case LLAMA_CVEC_STREAM_CONCAT:
                {
                    ggml_tensor * proj = project(ggml_reshape_2d(ctx, cur_c, ne0 * ne1, ne2));

                    out = ggml_sub(ctx, cur, ggml_reshape_3d(ctx, proj, ne0, ne1, ne2));
                } break;
            case LLAMA_CVEC_STREAM_MEAN:
                {
                    ggml_tensor * mean = ggml_cont(ctx, ggml_permute(ctx, cur_c, 1, 0, 2, 3)); // [n_streams, n_embd, n_tokens]
                    mean = ggml_scale(ctx, ggml_sum_rows(ctx, mean), 1.0f / (float) n_streams);

                    ggml_tensor * proj = project(ggml_reshape_2d(ctx, mean, ne0, ne2));
                    proj = ggml_reshape_3d(ctx, proj, ne0, 1, ne2);

                    // explicit repeat: not every backend can broadcast this shape inside the subtraction
                    out = ggml_sub(ctx, cur, ggml_repeat(ctx, proj, cur));
                } break;
            case LLAMA_CVEC_STREAM_SINGLE:
                {
                    ggml_tensor * s0 = ggml_cont(ctx, ggml_view_3d(ctx, cur_c, ne0, 1, ne2, cur_c->nb[1], cur_c->nb[2], 0));

                    ggml_tensor * proj = project(ggml_reshape_2d(ctx, s0, ne0, ne2));
                    s0 = ggml_sub(ctx, s0, ggml_reshape_3d(ctx, proj, ne0, 1, ne2));

                    ggml_tensor * rest = ggml_cont(ctx, ggml_view_3d(ctx, cur_c, ne0, ne1 - 1, ne2, cur_c->nb[1], cur_c->nb[2], cur_c->nb[1]));

                    out = ggml_concat(ctx, s0, rest, 1);
                } break;
            default:
                GGML_ABORT("unknown control vector stream convention");
        }
    }

    return type_cur == GGML_TYPE_F32 ? out : ggml_cast(ctx, out, type_cur);
}

void llama_adapter_cvec::scaled_transpose(
        const float * directions,
        const float * alphas,
        int32_t width,
        int32_t n_dir,
        float * out_t) {
    for (int32_t i = 0; i < width; ++i) {
        for (int32_t j = 0; j < n_dir; ++j) {
            out_t[(size_t) i * n_dir + j] = alphas[j] * directions[(size_t) j * width + i];
        }
    }
}

int32_t llama_adapter_cvec::orthonormalize_layer(
        const float * src,
        int32_t n_embd,
        int32_t n_dir,
        float scale,
        float * out_d,
        float * out_dt) {
    const size_t layer_stride = (size_t) n_embd * (size_t) n_dir;
    std::fill(out_d,  out_d  + layer_stride, 0.0f);
    std::fill(out_dt, out_dt + layer_stride, 0.0f);

    int32_t n_valid = 0;
    for (int32_t j = 0; j < n_dir; ++j) {
        const float * col_src = src + (size_t) j * n_embd;
        float * dst = out_d + (size_t) j * n_embd;
        std::memcpy(dst, col_src, (size_t) n_embd * sizeof(float));

        for (int32_t p = 0; p < j; ++p) {
            const float * prev = out_d + (size_t) p * n_embd;
            double dot = 0.0;
            for (int32_t i = 0; i < n_embd; ++i) {
                dot += (double) dst[i] * (double) prev[i];
            }
            if (dot != 0.0) {
                for (int32_t i = 0; i < n_embd; ++i) {
                    dst[i] = (float) ((double) dst[i] - dot * (double) prev[i]);
                }
            }
        }

        double norm2 = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) {
            norm2 += (double) dst[i] * (double) dst[i];
        }
        if (norm2 > 1e-12) {
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (int32_t i = 0; i < n_embd; ++i) {
                dst[i] = (float) ((double) dst[i] * inv_norm);
            }
            n_valid++;
        } else {
            std::fill(dst, dst + n_embd, 0.0f);
        }
    }

    if (n_valid > 0 && scale != 0.0f) {
        for (int32_t i = 0; i < n_embd; ++i) {
            for (int32_t j = 0; j < n_dir; ++j) {
                out_dt[(size_t) i * n_dir + j] = scale * out_d[(size_t) j * n_embd + i];
            }
        }
    }

    return n_valid;
}

bool llama_adapter_cvec_rows::steers(llama_seq_id seq_id, llama_pos pos) const {
    return !limited || std::any_of(ranges.begin(), ranges.end(), [&](const llama_cvec_row_range & r) {
        return r.seq_id == seq_id && r.p0 <= pos && pos < r.p1;
    });
}

enum llama_cvec_rows_mode llama_adapter_cvec_rows::mode_of(const llama_ubatch & ubatch) const {
    if (!limited) {
        return LLAMA_CVEC_ROWS_ALL;
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += steers(ubatch.seq_id[i][0], ubatch.pos[i]);
    }
    return n == 0 ? LLAMA_CVEC_ROWS_NONE : n == ubatch.n_tokens ? LLAMA_CVEC_ROWS_ALL : LLAMA_CVEC_ROWS_SOME;
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir == nullptr) {
        return cur;
    }

    if (mode == LLAMA_CVEC_MODE_ADD) {
        if (n_streams > 1 && stream_convention == LLAMA_CVEC_STREAM_CONCAT) {
            GGML_ASSERT(cur->ne[1] == n_streams);
            layer_dir = ggml_reshape_3d(ctx, layer_dir, cur->ne[0], n_streams, 1);
        }
        return ggml_add(ctx, cur, layer_dir);
    }

    return build_project_graph(ctx, cur, layer_dir, tensor_t_for(il), mode, tensor_bias_for(il), stream_convention, n_streams);
}

bool llama_adapter_cvec::init(
        const llama_model & model,
        int32_t width,
        int32_t new_n_dir,
        enum llama_cvec_mode new_mode,
        const uint8_t * layer_mask,
        bool with_bias) {
    const auto & hparams = model.hparams;

    tensors.clear();
    tensors_t.clear();
    tensors_bias.clear();
    layer_active.clear();
    bufs.clear();
    ctxs.clear();

    const bool need_transpose = (new_mode != LLAMA_CVEC_MODE_ADD);
    const size_t tensors_per_layer = (need_transpose ? 2u : 1u) + (with_bias ? 1u : 0u);

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer() * tensors_per_layer * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.assign(hparams.n_layer(), nullptr);
    if (need_transpose) {
        tensors_t.assign(hparams.n_layer(), nullptr);
    }
    if (with_bias) {
        tensors_bias.assign(hparams.n_layer(), nullptr);
    }
    layer_active.assign(hparams.n_layer(), 0);

    for (size_t il = 0; il < hparams.n_layer(); il++) {
        // without a mask there's never a tensor for layer 0
        if (layer_mask ? !layer_mask[il] : il == 0) {
            continue;
        }
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        if (need_transpose) {
            tensors[il]   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, new_n_dir);
            tensors_t[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, new_n_dir, width);
        } else {
            tensors[il] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        }
        if (with_bias) {
            tensors_bias[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, new_n_dir, 1);
        }
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    n_dir = new_n_dir;
    mode  = new_mode;

    return true;
}

void llama_adapter_cvec::deactivate() {
    layer_start = -1;
    layer_end   = -1;
    std::fill(layer_active.begin(), layer_active.end(), 0);
    version++;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    return apply_ex(model, data, len, n_embd, 1, il_start, il_end, LLAMA_CVEC_MODE_ADD, 1.0f);
}

bool llama_adapter_cvec::apply_ex(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t new_n_dir,
        int32_t il_start,
        int32_t il_end,
        enum llama_cvec_mode new_mode,
        float new_scale) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        deactivate();
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (new_n_dir <= 0) {
        LLAMA_LOG_ERROR("%s: invalid control vector direction count %d\n", __func__, new_n_dir);
        return false;
    }

    if (new_mode == LLAMA_CVEC_MODE_ADD && new_n_dir != 1) {
        LLAMA_LOG_ERROR("%s: additive control vector mode requires n_dir == 1 (got %d)\n", __func__, new_n_dir);
        return false;
    }

    if (new_mode != LLAMA_CVEC_MODE_ADD &&
            new_mode != LLAMA_CVEC_MODE_PROJECT &&
            new_mode != LLAMA_CVEC_MODE_PROJECT_POS) {
        LLAMA_LOG_ERROR("%s: unknown control vector mode %d\n", __func__, (int) new_mode);
        return false;
    }

    const bool need_reinit = tensors.empty() || is_glp || n_dir != new_n_dir || mode != new_mode;
    if (need_reinit) {
        if (!init(model, n_embd, new_n_dir, new_mode, nullptr, false)) {
            return false;
        }
        is_glp            = false;
        n_streams         = 1;
        stream_convention = LLAMA_CVEC_STREAM_PER_STREAM;
    }

    layer_start = il_start;
    layer_end   = il_end;
    scale       = new_scale;
    std::fill(layer_active.begin(), layer_active.end(), 0);

    const size_t layer_stride = (size_t) n_embd * (size_t) new_n_dir;

    if (new_mode == LLAMA_CVEC_MODE_ADD) {
        for (size_t il = 1; il < hparams.n_layer(); il++) {
            assert(tensors[il] != nullptr);

            const size_t off = (size_t) n_embd * (il - 1);
            if (off + (size_t) n_embd <= len) {
                bool nonzero = false;
                for (int32_t i = 0; i < n_embd; ++i) {
                    if (data[off + i] != 0.0f) {
                        nonzero = true;
                        break;
                    }
                }
                ggml_backend_tensor_set(tensors[il], data + off, 0, (size_t) n_embd * ggml_element_size(tensors[il]));
                layer_active[il] = nonzero ? 1 : 0;
            }
        }
    } else {
        // Projection mode: per-layer modified Gram-Schmidt orthonormalization into D [n_embd, k]
        // and scaled transpose D_t [k, n_embd] where D_t[j, i] = scale * D[i, j].
        std::vector<float> ortho(layer_stride, 0.0f);
        std::vector<float> ortho_t(layer_stride, 0.0f);

        for (size_t il = 1; il < hparams.n_layer(); il++) {
            assert(tensors[il] != nullptr && tensors_t[il] != nullptr);

            const size_t off = layer_stride * (il - 1);
            if (off + layer_stride > len) {
                continue;
            }

            const int32_t n_valid = orthonormalize_layer(
                    data + off, n_embd, new_n_dir, new_scale, ortho.data(), ortho_t.data());

            if (n_valid > 0 && new_scale != 0.0f) {
                ggml_backend_tensor_set(tensors[il],   ortho.data(),   0, layer_stride * sizeof(float));
                ggml_backend_tensor_set(tensors_t[il], ortho_t.data(), 0, layer_stride * sizeof(float));
                layer_active[il] = 1;
            }
        }
    }

    version++;
    return true;
}

bool llama_adapter_cvec::apply_glp(const llama_model & model, const llama_cvec_glp_params * params) {
    if (params == nullptr) {
        deactivate();
        return true;
    }

    const auto & hparams = model.hparams;
    const auto & p       = *params;

    const int32_t n_embd  = (int32_t) hparams.n_embd;
    const int32_t n_layer = (int32_t) hparams.n_layer();
    const int32_t n_copy  = (int32_t) std::max(1u, hparams.dsv4_hc_mult);

    if (p.directions == nullptr || p.alphas == nullptr || p.layer_mask == nullptr) {
        LLAMA_LOG_ERROR("%s: directions, alphas and layer_mask are required\n", __func__);
        return false;
    }
    if (p.n_dir <= 0 || p.n_layer <= 0 || p.n_layer > n_layer) {
        LLAMA_LOG_ERROR("%s: invalid shape (n_dir = %d, n_layer = %d, the model has %d layers)\n", __func__, p.n_dir, p.n_layer, n_layer);
        return false;
    }
    if (p.il_start < 0 || p.il_end < p.il_start) {
        LLAMA_LOG_ERROR("%s: invalid layer range [%d, %d]\n", __func__, p.il_start, p.il_end);
        return false;
    }
    if (p.mode != LLAMA_CVEC_MODE_ADD && p.mode != LLAMA_CVEC_MODE_PROJECT && p.mode != LLAMA_CVEC_MODE_PROJECT_POS) {
        LLAMA_LOG_ERROR("%s: unknown control vector mode %d\n", __func__, (int) p.mode);
        return false;
    }
    if (p.mode == LLAMA_CVEC_MODE_ADD && (p.probes != nullptr || p.biases != nullptr)) {
        LLAMA_LOG_ERROR("%s: probes and biases need a projection mode\n", __func__);
        return false;
    }

    int64_t width_expected = n_embd;
    switch (p.stream_convention) {
        case LLAMA_CVEC_STREAM_PER_STREAM:
        case LLAMA_CVEC_STREAM_SINGLE:
        case LLAMA_CVEC_STREAM_MEAN:
            break;
        case LLAMA_CVEC_STREAM_CONCAT:
            width_expected *= n_copy;
            break;
        default:
            LLAMA_LOG_ERROR("%s: unknown stream convention %d\n", __func__, (int) p.stream_convention);
            return false;
    }
    if (p.width != width_expected) {
        LLAMA_LOG_ERROR("%s: control vector width %d does not match the model (expected %d: n_embd = %d, streams = %d)\n",
                __func__, p.width, (int) width_expected, n_embd, n_copy);
        return false;
    }

    std::vector<uint8_t> active(n_layer, 0);
    bool any_active = false;
    bool any_bias   = false;
    for (int32_t il = p.il_start; il <= std::min(p.il_end, p.n_layer - 1); ++il) {
        if (!p.layer_mask[il]) {
            continue;
        }
        for (int32_t j = 0; j < p.n_dir; ++j) {
            const size_t idx = (size_t) il * p.n_dir + j;
            if (!std::isfinite(p.alphas[idx]) || (p.biases != nullptr && !std::isfinite(p.biases[idx]))) {
                LLAMA_LOG_ERROR("%s: non-finite alpha or bias at layer %d, direction %d\n", __func__, il, j);
                return false;
            }
            if (p.alphas[idx] != 0.0f) {
                active[il] = 1;
                any_active = true;
            }
        }
        if (active[il] && p.biases != nullptr) {
            for (int32_t j = 0; j < p.n_dir; ++j) {
                any_bias = any_bias || p.biases[(size_t) il * p.n_dir + j] != 0.0f;
            }
        }
    }

    deactivate();

    if (!any_active) {
        return true;
    }

    // additive vectors are summed into one direction per layer. SINGLE is stored as a CONCAT vector that is zero outside stream 0
    const bool is_add     = p.mode == LLAMA_CVEC_MODE_ADD;
    const bool add_single = is_add && n_copy > 1 && p.stream_convention == LLAMA_CVEC_STREAM_SINGLE;

    const int32_t new_n_dir = is_add ? 1 : p.n_dir;
    const int32_t new_width = add_single ? n_copy * p.width : p.width;

    is_glp = true;
    if (!init(model, new_width, new_n_dir, p.mode, active.data(), any_bias)) {
        return false;
    }

    n_streams         = n_copy;
    stream_convention = add_single ? LLAMA_CVEC_STREAM_CONCAT : p.stream_convention;
    scale             = 1.0f;

    const size_t layer_stride = (size_t) p.width * (size_t) p.n_dir;
    std::vector<float> buf;

    for (int32_t il = 0; il < n_layer; ++il) {
        if (!active[il]) {
            continue;
        }

        const float * dirs   = p.directions + (size_t) il * layer_stride;
        const float * alphas = p.alphas     + (size_t) il * p.n_dir;

        if (is_add) {
            buf.assign(new_width, 0.0f);
            for (int32_t j = 0; j < p.n_dir; ++j) {
                for (int32_t i = 0; i < p.width; ++i) {
                    buf[i] += alphas[j] * dirs[(size_t) j * p.width + i];
                }
            }
            ggml_backend_tensor_set(tensors[il], buf.data(), 0, buf.size() * sizeof(float));
            continue;
        }

        const float * read = p.probes ? p.probes + (size_t) il * layer_stride : dirs;
        ggml_backend_tensor_set(tensors[il], read, 0, layer_stride * sizeof(float));

        buf.resize(layer_stride);
        scaled_transpose(dirs, alphas, p.width, p.n_dir, buf.data());
        ggml_backend_tensor_set(tensors_t[il], buf.data(), 0, layer_stride * sizeof(float));

        if (any_bias) {
            ggml_backend_tensor_set(tensors_bias[il], p.biases + (size_t) il * p.n_dir, 0, (size_t) p.n_dir * sizeof(float));
        }
    }

    layer_active = std::move(active);
    layer_start  = p.il_start;
    layer_end    = p.il_end;

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

bool llama_adapter_lora::has_weight(const ggml_tensor * w) const {
    if (w == nullptr) {
        return false;
    }

    return ab_map.find(std::string(w->name)) != ab_map.end();
}

// integer key under either prefix, `def` if absent. Throws on a wrong type or a value outside [0, INT32_MAX]
static int32_t llama_adapter_selfdraft_int(const gguf_context * ctx, const std::initializer_list<const char *> & keys, int32_t def) {
    for (const char * key : keys) {
        const int64_t id = gguf_find_key(ctx, key);
        if (id < 0) {
            continue;
        }
        int64_t v = -1;
        switch (gguf_get_kv_type(ctx, id)) {
            case GGUF_TYPE_UINT32: v = gguf_get_val_u32(ctx, id); break;
            case GGUF_TYPE_INT32:  v = gguf_get_val_i32(ctx, id); break;
            case GGUF_TYPE_UINT64: v = (int64_t) std::min<uint64_t>(gguf_get_val_u64(ctx, id), INT64_MAX); break;
            case GGUF_TYPE_INT64:  v = gguf_get_val_i64(ctx, id); break;
            default: throw std::runtime_error(format("invalid gguf type for %s", key));
        }
        if (v < 0 || v > INT32_MAX) {
            throw std::runtime_error(format("%s is out of range", key));
        }
        return (int32_t) v;
    }
    return def;
}

static llama_adapter_selfdraft llama_adapter_selfdraft_parse(const gguf_context * ctx) {
    llama_adapter_selfdraft res;
    res.mask_token_id = llama_adapter_selfdraft_int(ctx, { "adapter.selfdraft.mask_token_id", "selfdraft.mask_token_id" }, -1);
    if (res.mask_token_id < 0) {
        return res;
    }
    res.width = llama_adapter_selfdraft_int(ctx, { "adapter.selfdraft.width", "adapter.selfdraft.default_width",
            "selfdraft.width", "selfdraft.default_width" }, 0);
    res.rank  = llama_adapter_selfdraft_int(ctx, { "adapter.selfdraft.rank", "selfdraft.rank" }, 0);
    for (const char * key : { "adapter.selfdraft.mode", "selfdraft.mode" }) {
        const int64_t id = gguf_find_key(ctx, key);
        if (id < 0) {
            continue;
        }
        if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
            throw std::runtime_error(format("invalid gguf type for %s", key));
        }
        res.mode = gguf_get_val_str(ctx, id);
        break;
    }
    return res;
}

// LLAMA_SELFDRAFT_STACK_QKV_A (default 1): one product for the three A matrices instead of three
static bool llama_adapter_selfdraft_stack_enabled() {
    const char * e = getenv("LLAMA_SELFDRAFT_STACK_QKV_A");
    return e == nullptr || e[0] == '\0' || atoi(e) != 0;
}

float llama_adapter_resolve_lora_alpha(float raw_alpha, bool has_key, bool * out_zero_fallback) {
    if (out_zero_fallback != nullptr) {
        *out_zero_fallback = false;
    }
    if (!has_key) {
        if (out_zero_fallback != nullptr) {
            *out_zero_fallback = true;
        }
        return 0.0f;
    }
    if (!std::isfinite(raw_alpha) || raw_alpha < 0.0f) {
        throw std::runtime_error(format("invalid adapter.lora.alpha=%g (must be finite and >= 0)", (double) raw_alpha));
    }
    if (raw_alpha == 0.0f) {
        // matches both +0.0 and -0.0: treat alpha == 0 as alpha == rank (effective scale = user_scale)
        if (out_zero_fallback != nullptr) {
            *out_zero_fallback = true;
        }
        return 0.0f;
    }
    return raw_alpha;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter, const char * path_lora) {
    // q/k rows are in another order than in the GGUF file, which adapters are made for: the deltas would land on wrong rows
    if (model.hparams.rope_half_layout) {
        throw std::runtime_error("LoRA adapters are not supported on the FITQ folder form of this model "
                                 "(its attention key order differs from the GGUF file the adapter was made for)");
    }

    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        const std::string alpha_key = llm_kv(LLM_KV_ADAPTER_LORA_ALPHA);
        const int alpha_id = gguf_find_key(gguf_ctx, alpha_key.c_str());
        const bool has_alpha = alpha_id >= 0;
        const float raw_alpha = has_alpha ? gguf_get_val_f32(gguf_ctx, alpha_id) : 0.0f;
        bool zero_fallback = false;
        adapter.alpha = llama_adapter_resolve_lora_alpha(raw_alpha, has_alpha, &zero_fallback);
        if (zero_fallback) {
            LLAMA_LOG_WARN("%s: LoRA adapter '%s' %s; falling back to alpha == rank (effective scale = user_scale)\n",
                    __func__,
                    path_lora ? path_lora : "<file>",
                    has_alpha ? "has adapter.lora.alpha == 0.0" : "is missing adapter.lora.alpha metadata");
        }

        adapter.selfdraft = llama_adapter_selfdraft_parse(gguf_ctx);

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    const bool stack_qkv = adapter.selfdraft.mask_token_id >= 0 && llama_adapter_selfdraft_stack_enabled();
    const size_t n_tensors_ctx = (size_t) n_tensors + (stack_qkv ? model.layers.size() : 0);

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors_ctx*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (name.rfind("output_tier", 0) == 0) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets the frequency-tiered output head (LLAMA_HEAD_TIERS), which is not supported");
        }
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        if (stack_qkv && adapter.ab_map.count(name)) {
            continue; // created with the attn_k weight of its layer, the first of the three in map order
        }

        const std::string sfx_k = "attn_k.weight";
        if (stack_qkv && str_endswith(name, sfx_k)) {
            const std::string prefix = name.substr(0, name.size() - sfx_k.size());
            const std::string names[3] = { prefix + "attn_q.weight", name, prefix + "attn_v.weight" };
            bool ok = true;
            int64_t n_rows = 0;
            for (const auto & n : names) {
                const auto   it_w = ab_map.find(n);
                const auto * base = model.get_tensor(n.c_str());
                ok = ok && it_w != ab_map.end() && it_w->second.a && it_w->second.b && base != nullptr &&
                    ggml_backend_buffer_get_type(base->buffer) == ggml_backend_buffer_get_type(model_tensor->buffer) &&
                    it_w->second.a->type == w.a->type && it_w->second.a->ne[0] == w.a->ne[0] &&
                    // the B products read slices of the A output rows, which only the fast kernels take
                    it_w->second.a->ne[1] % 16 == 0 && it_w->second.a->type == GGML_TYPE_F16 && it_w->second.b->type == GGML_TYPE_F16 &&
                    it_w->second.a->ne[1] == it_w->second.b->ne[0] &&
                    base->ne[0] == it_w->second.a->ne[0] && base->ne[1] == it_w->second.b->ne[1];
                n_rows += ok ? it_w->second.a->ne[1] : 0;
            }
            if (ok) {
                ggml_tensor * stack = ggml_new_tensor_2d(dev_ctx, w.a->type, w.a->ne[0], n_rows);
                ggml_format_name(stack, "%sattn_qkv.lora_a", prefix.c_str());
                int64_t row = 0;
                for (const auto & n : names) {
                    const auto & src = ab_map.at(n);
                    ggml_tensor * view_a = ggml_view_2d(dev_ctx, stack, src.a->ne[0], src.a->ne[1], stack->nb[1], row*stack->nb[1]);
                    ggml_tensor * dev_b  = ggml_dup_tensor(dev_ctx, src.b);
                    ggml_set_name(view_a, src.a->name);
                    ggml_set_name(dev_b, src.b->name);
                    llama_adapter_lora_weight lw(view_a, dev_b);
                    lw.a_stack = stack;
                    lw.a_row   = row;
                    adapter.ab_map[n] = lw;
                    row += src.a->ne[1];
                }
                continue;
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);

    // warn once at load if this adapter targets host-resident routed experts on a GPU run
    bool has_gpu = false;
    for (const auto & d : model.devices) {
        if (d.dev != nullptr && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            has_gpu = true;
            break;
        }
    }
    if (has_gpu) {
        std::unordered_set<const ggml_tensor *> seen_exps;
        size_t n_host_exps = 0;
        for (const auto & layer : model.layers) {
            for (const ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
                if (w == nullptr || !seen_exps.insert(w).second) {
                    continue;
                }
                if (w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer) && adapter.has_weight(w)) {
                    n_host_exps++;
                }
            }
        }
        if (n_host_exps > 0) {
            const char * adapter_name = (path_lora && *path_lora) ? path_lora : "<adapter>";
            LLAMA_LOG_WARN("%s: LoRA adapter '%s' targets %zu host-resident routed expert tensor(s); "
                    "prompt processing will be slow on this preset because those layers cannot use the GPU expert streamer. "
                    "Merge the adapter into the model file with llama-export-lora for fast prompt processing.\n",
                    __func__, adapter_name, n_host_exps);
        }
    }
}

static llama_adapter_lora * llama_adapter_lora_init_from_file_ptr_impl(llama_model * model, FILE * file, const char * path_lora) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter, path_lora);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr_impl(model, file, path_lora);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    return llama_adapter_lora_init_from_file_ptr_impl(model, file, nullptr);
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
