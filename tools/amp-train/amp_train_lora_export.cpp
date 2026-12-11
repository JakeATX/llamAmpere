#include "amp_train_internal.h"

#include "ggml.h"
#include "gguf.h"

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

struct GgufDeleter {
    void operator()(gguf_context * p) const { if (p) gguf_free(p); }
};
struct GgmlDeleter {
    void operator()(ggml_context * p) const { if (p) ggml_free(p); }
};

bool ends_with(const std::string & s, const char * suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool starts_with(const std::string & s, const char * pre) {
    const size_t n = std::strlen(pre);
    return s.size() >= n && s.compare(0, n, pre) == 0;
}

ggml_type amp_to_ggml_export_type(amp_dtype_t dt) {
    switch (dt) {
        case AMP_DTYPE_F32:  return GGML_TYPE_F32;
        case AMP_DTYPE_F16:  return GGML_TYPE_F16;
        case AMP_DTYPE_BF16: return GGML_TYPE_BF16;
        default:             return GGML_TYPE_COUNT;
    }
}

bool convert_buffer(const void * src, amp_dtype_t src_dt, amp_dtype_t dst_dt, size_t n_elems, std::vector<uint8_t> & dst) {
    const size_t dst_eb = amp_train::dtype_nbytes(dst_dt);
    if (dst_eb == 0 || n_elems > std::numeric_limits<size_t>::max() / dst_eb) {
        return false;
    }
    dst.resize(n_elems * dst_eb);
    if (src_dt == dst_dt) {
        if (n_elems > 0) {
            std::memcpy(dst.data(), src, dst.size());
        }
        return true;
    }

    auto load_f32 = [&](size_t i) -> float {
        if (src_dt == AMP_DTYPE_F32)  return ((const float *) src)[i];
        if (src_dt == AMP_DTYPE_F16)  return amp_train::f16_to_f32(((const uint16_t *) src)[i]);
        if (src_dt == AMP_DTYPE_BF16) return amp_train::bf16_to_f32(((const uint16_t *) src)[i]);
        if (src_dt == AMP_DTYPE_F64)  return (float) ((const double *) src)[i];
        return 0.0f;
    };

    if (dst_dt == AMP_DTYPE_F32) {
        float * out = (float *) dst.data();
        for (size_t i = 0; i < n_elems; ++i) out[i] = load_f32(i);
        return true;
    }
    if (dst_dt == AMP_DTYPE_F16) {
        uint16_t * out = (uint16_t *) dst.data();
        for (size_t i = 0; i < n_elems; ++i) out[i] = amp_train::f32_to_f16_rn(load_f32(i));
        return true;
    }
    if (dst_dt == AMP_DTYPE_BF16) {
        uint16_t * out = (uint16_t *) dst.data();
        for (size_t i = 0; i < n_elems; ++i) out[i] = amp_train::f32_to_bf16_rn(load_f32(i));
        return true;
    }
    return false;
}

bool checked_nelems(int32_t n_dims, const int64_t ne[4], size_t * out_n) {
    if (n_dims < 2 || n_dims > 3) {
        return false;
    }
    size_t prod = 1;
    for (int32_t d = 0; d < n_dims; ++d) {
        if (ne[d] <= 0 || (uint64_t) ne[d] > std::numeric_limits<size_t>::max() / prod) {
            return false;
        }
        prod *= (size_t) ne[d];
    }
    *out_n = prod;
    return true;
}

} // namespace

extern "C" {

amp_status_t amp_lora_export_gguf(
    const char *                   out_path,
    const char *                   arch,
    float                          alpha,
    const amp_lora_tensor_desc_t * tensors,
    int32_t                        n_tensors,
    const uint32_t *               alora_tokens,
    int32_t                        n_alora_tokens,
    int32_t                        is_tied_embeddings) {
    try {
        amp_train::clear_err();
        if (!out_path || !*out_path || !arch || !*arch || !tensors || n_tensors <= 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_lora_export_gguf: invalid arguments");
        }
        if (n_alora_tokens < 0 || (n_alora_tokens > 0 && !alora_tokens)) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_lora_export_gguf: invalid alora_tokens");
        }

        // Validate all descriptors BEFORE creating any file or context (matches src/llama-adapter.cpp).
        std::unordered_set<std::string> seen_names;
        amp_dtype_t first_export_dt = tensors[0].export_dtype;
        bool uniform_export_dt = true;

        for (int32_t i = 0; i < n_tensors; ++i) {
            const auto & d = tensors[i];
            if (!d.base_name || !*d.base_name || !d.data_a || !d.data_b) {
                return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_lora_export_gguf: null field at tensor %d", i);
            }
            const std::string bname(d.base_name);
            if (bname.size() + 7u >= GGML_MAX_NAME) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_lora_export_gguf: tensor name '%s' too long for '.lora_a'/'.lora_b' suffix (max %d chars)",
                    d.base_name, GGML_MAX_NAME - 8);
            }
            if (!seen_names.insert(bname).second) {
                return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_lora_export_gguf: duplicate base tensor '%s'", d.base_name);
            }
            if (starts_with(bname, "output_tier")) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_lora_export_gguf: target '%s' is frequency-tiered output head (unsupported by llama-adapter)", d.base_name);
            }
            if (bname.find("hadamard") != std::string::npos) {
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_lora_export_gguf: target '%s' is a hadamard lookup table (unsupported)", d.base_name);
            }
            const bool is_tok_embd = ends_with(bname, "token_embd.weight");
            if (is_tok_embd && is_tied_embeddings) {
                // Tied embeddings reuse token_embd as output.weight with incompatible LoRA shape orientation.
                return amp_train::set_err(AMP_ERR_FORMAT,
                    "amp_lora_export_gguf: token_embd.weight LoRA is forbidden when embeddings are tied");
            }
            if (amp_to_ggml_export_type(d.export_dtype) == GGML_TYPE_COUNT) {
                return amp_train::set_err(AMP_ERR_INVALID_ARG,
                    "amp_lora_export_gguf: unsupported export_dtype %d for '%s'", (int) d.export_dtype, d.base_name);
            }
            if (d.export_dtype != first_export_dt) {
                uniform_export_dt = false;
            }
            size_t na = 0, nb = 0;
            if (!checked_nelems(d.n_dims, d.ne_a, &na) || !checked_nelems(d.n_dims, d.ne_b, &nb)) {
                return amp_train::set_err(AMP_ERR_INVALID_ARG,
                    "amp_lora_export_gguf: invalid shape for '%s' (n_dims=%d)", d.base_name, d.n_dims);
            }
            if (is_tok_embd) {
                if (d.n_dims != 2 || d.ne_a[0] != d.ne_b[0]) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_lora_export_gguf: token_embd LoRA requires 2D ne_a=[r,V], ne_b=[r,D] (got ne_a[0]=%lld ne_b[0]=%lld)",
                        (long long) d.ne_a[0], (long long) d.ne_b[0]);
                }
            } else {
                // Exact llama-adapter.cpp invariant (lines 382-387): w.a->ne[1] == w.b->ne[0] (rank)
                if (d.ne_a[1] != d.ne_b[0]) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_lora_export_gguf: '%s' rank mismatch ne_a[1]=%lld != ne_b[0]=%lld",
                        d.base_name, (long long) d.ne_a[1], (long long) d.ne_b[0]);
                }
                if (d.n_dims == 3 && d.ne_a[2] != d.ne_b[2]) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_lora_export_gguf: 3D MoE '%s' expert count mismatch ne_a[2]=%lld != ne_b[2]=%lld",
                        d.base_name, (long long) d.ne_a[2], (long long) d.ne_b[2]);
                }
            }
        }

        std::unique_ptr<gguf_context, GgufDeleter> gctx(gguf_init_empty());
        if (!gctx) {
            return amp_train::set_err(AMP_ERR_OOM, "amp_lora_export_gguf: gguf_init_empty failed");
        }

        // Exact metadata keys checked by src/llama-adapter.cpp (lines 214-250).
        gguf_set_val_str(gctx.get(), "general.type", "adapter");
        gguf_set_val_str(gctx.get(), "general.architecture", arch);
        gguf_set_val_str(gctx.get(), "adapter.type", "lora");
        gguf_set_val_f32(gctx.get(), "adapter.lora.alpha", alpha);
        if (uniform_export_dt) {
            const uint32_t ftype = (first_export_dt == AMP_DTYPE_F32)  ? 0u
                                 : (first_export_dt == AMP_DTYPE_F16)  ? 1u
                                 : (first_export_dt == AMP_DTYPE_BF16) ? 32u : 0u;
            gguf_set_val_u32(gctx.get(), "general.file_type", ftype);
        }
        if (n_alora_tokens > 0) {
            gguf_set_arr_data(gctx.get(), "adapter.lora.alora_invocation_tokens", GGUF_TYPE_UINT32, alora_tokens, (size_t) n_alora_tokens);
        }

        // Create ggml_context (no_alloc=true) holding metadata descriptors pointing into owned converted buffers.
        const size_t n_meta = (size_t) n_tensors * 2u;
        ggml_init_params gparams = {
            /* .mem_size   = */ n_meta * ggml_tensor_overhead() + 4096u,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        std::unique_ptr<ggml_context, GgmlDeleter> mctx(ggml_init(gparams));
        if (!mctx) {
            return amp_train::set_err(AMP_ERR_OOM, "amp_lora_export_gguf: ggml_init failed");
        }

        std::vector<std::vector<uint8_t>> owned_bufs;
        owned_bufs.reserve(n_meta);

        for (int32_t i = 0; i < n_tensors; ++i) {
            const auto & d = tensors[i];
            const ggml_type gt = amp_to_ggml_export_type(d.export_dtype);
            size_t na = 0, nb = 0;
            checked_nelems(d.n_dims, d.ne_a, &na);
            checked_nelems(d.n_dims, d.ne_b, &nb);

            std::vector<uint8_t> buf_a, buf_b;
            if (!convert_buffer(d.data_a, d.src_dtype, d.export_dtype, na, buf_a) ||
                !convert_buffer(d.data_b, d.src_dtype, d.export_dtype, nb, buf_b)) {
                return amp_train::set_err(AMP_ERR_INTERNAL, "amp_lora_export_gguf: buffer conversion failed for '%s'", d.base_name);
            }

            ggml_tensor * ta = (d.n_dims == 3)
                ? ggml_new_tensor_3d(mctx.get(), gt, d.ne_a[0], d.ne_a[1], d.ne_a[2])
                : ggml_new_tensor_2d(mctx.get(), gt, d.ne_a[0], d.ne_a[1]);
            ggml_tensor * tb = (d.n_dims == 3)
                ? ggml_new_tensor_3d(mctx.get(), gt, d.ne_b[0], d.ne_b[1], d.ne_b[2])
                : ggml_new_tensor_2d(mctx.get(), gt, d.ne_b[0], d.ne_b[1]);

            const std::string name_a = std::string(d.base_name) + ".lora_a";
            const std::string name_b = std::string(d.base_name) + ".lora_b";
            ggml_set_name(ta, name_a.c_str());
            ggml_set_name(tb, name_b.c_str());

            owned_bufs.push_back(std::move(buf_a));
            ta->data = owned_bufs.back().data();
            owned_bufs.push_back(std::move(buf_b));
            tb->data = owned_bufs.back().data();

            gguf_add_tensor(gctx.get(), ta);
            gguf_add_tensor(gctx.get(), tb);
        }

        const bool ok = gguf_write_to_file(gctx.get(), out_path, false);
        if (!ok) {
            return amp_train::set_err(AMP_ERR_IO, "amp_lora_export_gguf: gguf_write_to_file('%s') failed", out_path);
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_lora_export_gguf exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_lora_export_gguf unknown exception");
    }
}

} // extern "C"
