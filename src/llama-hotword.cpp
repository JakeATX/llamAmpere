// HOTWORD-ROWS: Q8_0 LM-head rows for the most frequent tokens.
//
// LLAMA_HEAD_HOTWORD=<side file> (written by tools/hotword-head) loads output_hot.weight (Q8_0 [n_embd, K]) and
// output_hot.ids (I32 [K]) next to the model's own head. The graph (llm_graph_context::build_head_hotword) computes the
// K hot logits from these rows and writes them over the same logits of the file head. Unset, empty or "0": nothing is
// loaded and the graph is the base graph. Q8_0 and I32 are existing types; the model file is unchanged.
//
// The hot logits are not exact w.r.t. the file head (different rows), so the lever is KLD-gated.

#include "llama-model.h"
#include "llama-impl.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

// the conditions under which llama_head2_prepare (llama-model.cpp) hands the head to the CUDA two-stage head, minus the
// backend's own accept: used where that function has not run (the no_alloc memory-fit pass)
static bool head2_would_engage(const ggml_tensor * output, const ggml_tensor * tok_embd) {
    const char * env = getenv("LLAMA_HEAD2");
    const int mode = env ? atoi(env) : 0;
    const char * d1 = getenv("LLAMA_D1_HEAD");
    return (mode == 1 || mode == 2) && output != nullptr && output != tok_embd && output->type == GGML_TYPE_Q8_0 &&
            !(d1 && *d1) && ggml_backend_reg_by_name("CUDA") != nullptr;
}

void llama_model::load_head_hotword(int head2_state) {
    const char * path = getenv("LLAMA_HEAD_HOTWORD");
    if (path == nullptr || path[0] == '\0' || strcmp(path, "0") == 0) {
        return;
    }
    if (output == nullptr || output->buffer == nullptr || ggml_n_dims(output) != 2) {
        LLAMA_LOG_WARN("%s: LLAMA_HEAD_HOTWORD: the model has no loaded 2-D output head, hot rows not used\n", __func__);
        return;
    }
    // the two-stage head leaves non-top-K logits at -inf; finite hot logits written over them would break it. Refused
    // only when it is on (state from llama_head2_prepare; in the no_alloc pass, its conditions)
    if (head2_state > 0 || (head2_state < 0 && head2_would_engage(output, tok_embd))) {
        LLAMA_LOG_WARN("%s: LLAMA_HEAD_HOTWORD: not used, the LLAMA_HEAD2 two-stage head is on\n", __func__);
        return;
    }
    // only archs whose graph calls build_head_hotword (others would allocate rows that are never used)
    if (arch != LLM_ARCH_QWEN35 && arch != LLM_ARCH_QWEN4EXP && arch != LLM_ARCH_INKLING2 && arch != LLM_ARCH_INKLING2_LOOP) {
        LLAMA_LOG_WARN("%s: LLAMA_HEAD_HOTWORD: arch %s does not apply hot rows, not used\n", __func__, llm_arch_name(arch));
        return;
    }
    // placement: the hot rows live with the head. Supported: a GPU head (not tensor split), or a host head with no GPU
    // in the build. A host head on a GPU build (-ngl 0, -ot output=CPU, HEADLOAN) would put SET_ROWS on the GPU over a
    // host logits buffer; CPU_REPACK and META heads cannot be read row-wise or hold the derived tensors
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(output->buffer);
    {
        bool has_gpu = false;
        for (const auto & d : devices) {
            has_gpu = has_gpu || (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU);
        }
        ggml_backend_dev_t bdev = ggml_backend_buft_get_device(buft);
        const bool host_ok = ggml_backend_buft_is_host(buft) && !has_gpu;
        const bool dev_ok  = !ggml_backend_buft_is_host(buft) && bdev != nullptr &&
                ggml_backend_dev_type(bdev) == GGML_BACKEND_DEVICE_TYPE_GPU && split_mode() != LLAMA_SPLIT_MODE_TENSOR;
        if (!host_ok && !dev_ok) {
            LLAMA_LOG_WARN("%s: LLAMA_HEAD_HOTWORD: head on %s (host head on a GPU build, repacked or tensor split), hot rows not used\n",
                    __func__, ggml_backend_buft_name(buft));
            return;
        }
    }
    // memory-fit dry run (no_alloc): the hot rows go on a 0-size placeholder buffer like every weight, so the fit
    // counts their bytes; no data is read or written
    const bool dry = no_alloc();

    ggml_context * hctx = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &hctx };
    gguf_context * g = gguf_init_from_file(path, gp);
    if (g == nullptr) {
        throw std::runtime_error(format("LLAMA_HEAD_HOTWORD: cannot read %s", path));
    }
    struct closer {
        gguf_context * g; ggml_context * c;
        ~closer() { gguf_free(g); ggml_free(c); }
    } close_at_exit { g, hctx };

    ggml_tensor * w   = ggml_get_tensor(hctx, "output_hot.weight");
    ggml_tensor * ids = ggml_get_tensor(hctx, "output_hot.ids");
    const int64_t n_embd = output->ne[0];
    const int64_t n_head_rows = std::min<int64_t>(output->ne[1], (int64_t) vocab.n_tokens());
    if (w == nullptr || ids == nullptr || w->type != GGML_TYPE_Q8_0 || ids->type != GGML_TYPE_I32 ||
            !ggml_is_matrix(w) || w->ne[1] < 1 || w->ne[0] != n_embd || ids->ne[0] != w->ne[1] || ggml_nelements(ids) != w->ne[1]) {
        throw std::runtime_error(format("LLAMA_HEAD_HOTWORD: %s is not a hot-row file for a head of width %lld", path, (long long) n_embd));
    }
    const int64_t kid = gguf_find_key(g, "hotword.n_rows");
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_UINT32 && (int64_t) gguf_get_val_u32(g, kid) != output->ne[1]) {
        throw std::runtime_error(format("LLAMA_HEAD_HOTWORD: %s was built for a %u-row head, this head has %lld rows",
                path, gguf_get_val_u32(g, kid), (long long) output->ne[1]));
    }
    const int64_t k = w->ne[1];
    const int32_t * id = (const int32_t *) ids->data;
    for (int64_t i = 0; i < k; ++i) {
        if (id[i] < 0 || id[i] >= n_head_rows || (i > 0 && id[i] <= id[i - 1])) {
            throw std::runtime_error(format("LLAMA_HEAD_HOTWORD: %s: token id %d at %lld is out of range or not ascending",
                    path, id[i], (long long) i));
        }
    }

    // membership check: on a head type with row-wise dequant, the hot rows must point the same way as the file's rows
    // (a side file of another model fails here). Skipped: slab formats (16-row units, no row-wise dequant), a
    // Hadamard-folded head (rotated rows; the fork table and upstream prism.hadamard are one table, hdmd.rot, plus
    // hdmd.weight_blocks from the metadata), and the no_alloc pass (no data).
    float cos_min = 2.0f;
    const char * skip_why = "slab head type";
    if (dry) {
        skip_why = "no_alloc pass";
    } else if (hadamard_rotations.count(output) != 0 || hdmd.weight_blocks.count("output.weight") != 0) {
        skip_why = "Hadamard-folded head";
    }
    if (!dry) {
        const ggml_type ht = output->type;
        const bool row_wise = ht == GGML_TYPE_F32 || ht == GGML_TYPE_F16 || ht == GGML_TYPE_BF16 || ht == GGML_TYPE_Q8_0 ||
                ht == GGML_TYPE_Q6_K || ht == GGML_TYPE_Q5_K || ht == GGML_TYPE_Q4_K || ht == GGML_TYPE_Q3_K ||
                ht == GGML_TYPE_Q2_K || ht == GGML_TYPE_IQ4_XS || ht == GGML_TYPE_IQ4_NL || ht == GGML_TYPE_Q4_0 ||
                ht == GGML_TYPE_Q5_0;
        const ggml_type_traits * th = ggml_get_type_traits(ht);
        const ggml_type_traits * tq = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const bool rotated = hadamard_rotations.count(output) != 0 || hdmd.weight_blocks.count("output.weight") != 0;
        if (row_wise && !rotated && (ht == GGML_TYPE_F32 || th->to_float != nullptr) && ggml_is_contiguous(output)) {
            std::vector<uint8_t> raw(output->nb[1]);
            std::vector<float> a(n_embd), b(n_embd);
            const int64_t n_check = std::min<int64_t>(k, 8);
            for (int64_t j = 0; j < n_check; ++j) {
                const int64_t r = j * (k / n_check);
                ggml_backend_tensor_get(output, raw.data(), (size_t) id[r] * output->nb[1], output->nb[1]);
                if (ht == GGML_TYPE_F32) {
                    memcpy(a.data(), raw.data(), n_embd * sizeof(float));
                } else {
                    th->to_float(raw.data(), a.data(), n_embd);
                }
                tq->to_float((const char *) w->data + r * w->nb[1], b.data(), n_embd);
                double ab = 0.0, aa = 0.0, bb = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) {
                    ab += (double) a[i] * b[i];
                    aa += (double) a[i] * a[i];
                    bb += (double) b[i] * b[i];
                }
                cos_min = std::min(cos_min, (float) (ab / std::sqrt(std::max(aa * bb, 1e-30))));
            }
            if (cos_min < 0.9f) {
                throw std::runtime_error(format("LLAMA_HEAD_HOTWORD: %s does not match this model's head (row cosine %.3f < 0.9)",
                        path, cos_min));
            }
        }
    }

    // the head's own buffer type (checked above)
    // no_alloc: create_derived_tensor puts them on a 0-size placeholder buffer (sized by memory_breakdown)
    output_hot     = create_derived_tensor(buft, GGML_TYPE_Q8_0, n_embd, k, "output_hot.weight");
    output_hot_ids = create_derived_tensor(buft, GGML_TYPE_I32,  k,      1, "output_hot.ids");
    if (!dry) {
        ggml_backend_tensor_set(output_hot,     w->data,   0, ggml_nbytes(w));
        ggml_backend_tensor_set(output_hot_ids, ids->data, 0, ggml_nbytes(ids));
    }
    output_hot_max = id[k - 1];

    const int64_t kmode = gguf_find_key(g, "hotword.mode");
    const int64_t kcov  = gguf_find_key(g, "hotword.coverage");
    const char * mode_str = (kmode >= 0 && gguf_get_kv_type(g, kmode) == GGUF_TYPE_STRING) ? gguf_get_val_str(g, kmode) : "?";
    const float  cov_val  = (kcov  >= 0 && gguf_get_kv_type(g, kcov)  == GGUF_TYPE_FLOAT32) ? gguf_get_val_f32(g, kcov) : -1.0f;
    char cos_str[64];
    snprintf(cos_str, sizeof(cos_str), "skipped (%s)", skip_why);
    if (cos_min <= 1.5f) {
        snprintf(cos_str, sizeof(cos_str), "min %.4f", cos_min);
    }
    LLAMA_LOG_INFO("%s: LLAMA_HEAD_HOTWORD: %lld %s hot rows (coverage %.4f) as Q8_0 over the %s head, %.2f MiB on %s%s, row check %s\n",
            __func__, (long long) k, mode_str, cov_val,
            ggml_type_name(output->type), (ggml_nbytes(w) + ggml_nbytes(ids)) / 1048576.0, ggml_backend_buft_name(buft),
            dry ? " (no_alloc placeholder)" : "", cos_str);
}
