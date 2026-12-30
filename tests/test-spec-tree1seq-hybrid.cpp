// End-to-end hybrid TREE1SEQ test (N1 + N2):
// Builds a tiny synthetic Qwen3.5 hybrid model (GDN + short-conv k=4 + full attention)
// in memory and verifies that tree verify + llama_tree1seq_commit leaves recurrent state,
// conv cache, KV cache, and continued decode logits equivalent (and bit-identical on
// matched-width CPU paths) to a real chain verify of the accepted path across all
// recurrent rollback modes:
//   - n_rs_seq = 0 (no rollback snapshots)
//   - t_tree0 > 0 (chain prefix + tree columns in one ubatch, need_s_base = true)
//   - rs_ring (ring base preservation, pre-tree & post-commit rollback, wrap-around, ring fill)
//   - gdn_replay (ring + checkpoint for n <= n_rs_seq and n > n_rs_seq, pre-tree rollback)
//   - shift mode (LLAMA_RS_RING=0, n_rs_seq > 0)
//   - conv windows including above-root taps (n = 1, 2, 3, 4, 5)
//   - refusal checks (n_seq_max > 1, depth > GGML_TREE1SEQ_MAX_DEPTH, >10 live states,
//     multi-sequence ubatch loud failure, staging memory planning, GPU pre-launch refusal)

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-tree1seq.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#define CHECK(c) do { \
    if (!(c)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        exit(1); \
    } \
} while (0)

namespace {

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct scoped_env {
    std::string name;
    bool had_prev = false;
    std::string prev;

    scoped_env(const char * n, const char * val) : name(n) {
        const char * old = getenv(n);
        if (old != nullptr) {
            had_prev = true;
            prev = old;
        }
        set_env_var(n, val);
    }
    ~scoped_env() {
        if (had_prev) {
            set_env_var(name.c_str(), prev.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch a, struct gguf_context * ctx) : gguf_ctx(ctx), arch(a) {}

    void add_kv(enum llm_kv key, uint32_t     v) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }
    void add_kv(enum llm_kv key, float        v) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }
    void add_kv(enum llm_kv key, const char * v) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), v); }

    void add_kv(enum llm_kv key, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void add_kv(enum llm_kv key, const std::vector<uint64_t> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, v.data(), v.size());
    }
    void add_kv(enum llm_kv key, const std::vector<float> & v) {
        gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void add_kv(enum llm_kv key, const std::vector<std::string> & v) {
        std::vector<const char *> tmp(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            tmp[i] = v[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static constexpr uint32_t TEST_N_VOCAB = 128;
static constexpr uint32_t TEST_N_CTX   = 256;

static std::vector<float> g_pool;

static void init_weight_pool(uint32_t seed, float stdev) {
    g_pool.resize(1u << 20);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & x : g_pool) {
        x = dist(rng);
    }
}

// userdata set: norm weights around 1, as in a trained model. Around 0 the attention scores are so small that a token at a
// wrong position does not show in the logits
static void fill_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const size_t n = (size_t) ggml_nelements(tensor);
    const size_t start = std::hash<std::string>{}(tensor->name) % g_pool.size();
    std::vector<float> tmp(n);
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(g_pool.size() - pos, n - i);
        memcpy(tmp.data() + i, g_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
    if (strstr(tensor->name, "ssm_a") != nullptr) {
        for (float & v : tmp) {
            v = -fabsf(v);
        }
    }
    if (userdata != nullptr && strstr(tensor->name, "norm") != nullptr) {
        for (float & v : tmp) {
            v += 1.0f;
        }
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(n);
        for (size_t k = 0; k < n; ++k) {
            tmp16[k] = ggml_fp32_to_fp16(tmp[k]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected synthetic tensor type %d", (int) tensor->type);
    }
}

static bool silent_progress(float /*p*/, void * /*ud*/) {
    return true;
}

static gguf_context_ptr make_qwen35_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(LLM_ARCH_QWEN35, ret.get());

    const uint32_t n_vocab = TEST_N_VOCAB;
    const uint32_t n_ctx   = TEST_N_CTX;
    const uint32_t n_embd  = 256;
    const uint32_t n_head  = 2;
    const uint32_t n_head_kv = 2;
    const uint32_t n_ff    = 384;
    const uint32_t n_layer = 4; // layers 0, 2 = GDN + short-conv(k=4); layers 1, 3 = full attention
    const uint32_t n_head_dim = n_embd / n_head; // 128

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llama_arch_name(LLM_ARCH_QWEN35));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_head_dim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_head_dim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>{ n_head_dim / 4, n_head_dim / 4, n_head_dim / 4, n_head_dim / 4 });
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,               uint32_t(256)); // H_v = 2, S_v = 128
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,              uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,               uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,           n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,              uint32_t(2));

    std::vector<std::string> tok_list(n_vocab);
    std::vector<float>       tok_scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_list[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tok_list);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, tok_scores);

    return ret;
}

static llama_model_ptr make_model(ggml_backend_dev_t gpu_dev) {
    gguf_context_ptr gguf = make_qwen35_gguf();
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t devs[2] = { gpu_dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = gpu_dev != nullptr ? 99 : 0;

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), fill_tensor_data, &g_pool, mparams));
    CHECK(model != nullptr);

    // Virtual model loading creates optional scale side-tensors for TENSOR_NOT_REQUIRED entries;
    // clear them so KV layers stay plain F16 (no per-cell k_scale/v_scale) and matmuls stay unscaled.
    model->cls_out   = nullptr;
    model->cls_out_b = nullptr;
    for (auto & layer : model->layers) {
        layer.k_cache_s = nullptr;
        layer.v_cache_s = nullptr;
        layer.wq_s = layer.wk_s = layer.wv_s = layer.wo_s = nullptr;
        layer.wqkv_s = layer.wqkv_gate_s = nullptr;
        layer.ffn_gate_s = layer.ffn_down_s = layer.ffn_up_s = nullptr;
        layer.ssm_in_s = layer.ssm_out_s = layer.ssm_alpha_s = layer.ssm_beta_s = nullptr;
        layer.wq_in_s = layer.wk_in_s = layer.wv_in_s = layer.wo_in_s = nullptr;
        layer.wqkv_in_s = layer.wqkv_gate_in_s = nullptr;
        layer.ffn_gate_in_s = layer.ffn_down_in_s = layer.ffn_up_in_s = nullptr;
        layer.ssm_in_in_s = layer.ssm_out_in_s = layer.ssm_alpha_in_s = layer.ssm_beta_in_s = nullptr;
    }

    return model;
}

// A control: the rotary position of one row of a ubatch raised by one inside the graph, right before it is computed. A batch
// with such a position is refused, so this stands for a fault below the batch
struct pos_fault {
    int32_t row = -1, n_rows = 0;
    int     n_done = 0;
};
static bool pos_fault_eval(ggml_tensor * t, bool ask, void * data) {
    auto & f = *(pos_fault *) data;
    ggml_tensor * pos = t->op == GGML_OP_ROPE ? t->src[1] : nullptr;
    if (ask && f.n_done == 0 && f.row >= 0 && pos != nullptr && pos->ne[0] == 4*f.n_rows) {
        std::vector<int32_t> p((size_t) pos->ne[0]);
        ggml_backend_tensor_get(pos, p.data(), 0, p.size()*sizeof(int32_t));
        for (int32_t dim = 0; dim < 3; ++dim) { // the fourth is 0 for text
            p[(size_t) (dim*f.n_rows + f.row)]++;
        }
        ggml_backend_tensor_set(pos, p.data(), 0, p.size()*sizeof(int32_t));
        f.n_done++;
    }
    return !ask;
}

static llama_context_ptr make_ctx(
        llama_model * model,
        bool is_gpu,
        uint32_t n_rs_seq,
        bool gdn_replay,
        uint32_t n_seq_max = 1,
        bool one_state = false,
        pos_fault * fault = nullptr) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = TEST_N_CTX;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = n_seq_max;
    cparams.n_rs_seq        = n_rs_seq;
    cparams.gdn_replay      = gdn_replay;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_F16;
    cparams.type_v          = GGML_TYPE_F16;
    cparams.type_s          = GGML_TYPE_F32;
    cparams.offload_kqv     = is_gpu;
    cparams.op_offload      = is_gpu;
    cparams.no_perf         = true;
    if (fault != nullptr) {
        cparams.cb_eval           = pos_fault_eval;
        cparams.cb_eval_user_data = fault;
    }

    // replay with one state a sequence (the default) refuses trees: the replay cases here are about the layout with two
    scoped_env env_one("LLAMA_GDN_REPLAY_ONE", gdn_replay && !one_state ? "0" : nullptr);
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    CHECK(ctx != nullptr);
    return ctx;
}

static llama_memory_hybrid * get_hybrid(llama_context * ctx) {
    auto * h = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    CHECK(h != nullptr);
    return h;
}

static bool decode_seq_batch(
        llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos pos0,
        bool all_logits,
        std::vector<std::vector<float>> * out_logits = nullptr) {
    const int32_t n = (int32_t) toks.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; ++i) {
        common_batch_add(batch, toks[i], pos0 + i, { 0 }, all_logits || (i + 1 == n));
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return false;
    }
    if (out_logits != nullptr) {
        out_logits->clear();
        for (int32_t i = 0; i < n; ++i) {
            if (!all_logits && i + 1 != n) {
                continue;
            }
            const float * lg = llama_get_logits_ith(ctx, i);
            CHECK(lg != nullptr);
            out_logits->emplace_back(lg, lg + TEST_N_VOCAB);
        }
    }
    return true;
}

static bool decode_tree_batch(
        llama_context * ctx,
        const std::vector<llama_token> & prefix_toks,
        const std::vector<llama_token> & tree_toks,
        const std::vector<int32_t> & parent,
        llama_pos pos_start,
        std::vector<std::vector<float>> * out_tree_logits = nullptr) {
    const int32_t n_pref = (int32_t) prefix_toks.size();
    const int32_t n_cols = (int32_t) tree_toks.size();
    CHECK(n_cols == (int32_t) parent.size());

    std::vector<int32_t> depth(n_cols, 0);
    for (int32_t c = 1; c < n_cols; ++c) {
        depth[c] = depth[parent[c]] + 1;
    }

    CHECK(llama_tree1seq_set(ctx, 0, parent.data(), n_cols));

    llama_batch batch = llama_batch_init(n_pref + n_cols, 0, 1);
    for (int32_t i = 0; i < n_pref; ++i) {
        common_batch_add(batch, prefix_toks[i], pos_start + i, { 0 }, false);
    }
    const llama_pos tree_pos0 = pos_start + n_pref;
    for (int32_t c = 0; c < n_cols; ++c) {
        common_batch_add(batch, tree_toks[c], tree_pos0 + depth[c], { 0 }, true);
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return false;
    }
    if (out_tree_logits != nullptr) {
        out_tree_logits->resize(n_cols);
        for (int32_t c = 0; c < n_cols; ++c) {
            const float * lg = llama_get_logits_ith(ctx, n_pref + c);
            CHECK(lg != nullptr);
            (*out_tree_logits)[c].assign(lg, lg + TEST_N_VOCAB);
        }
    }
    return true;
}

// Capture KV metadata and tensor payloads separately via llama_io_write_i.
struct kv_snapshot {
    struct tensor_chunk {
        ggml_type            type = GGML_TYPE_F32;
        std::vector<uint8_t> bytes;
    };
    std::vector<uint8_t>      meta;
    std::vector<tensor_chunk> chunks;
};

struct kv_capture_writer : public llama_io_write_i {
    kv_snapshot snap;
    size_t      total = 0;

    void write(const void * src, size_t size) override {
        const auto * p = (const uint8_t *) src;
        snap.meta.insert(snap.meta.end(), p, p + size);
        total += size;
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        kv_snapshot::tensor_chunk ch;
        ch.type = tensor->type;
        ch.bytes.resize(size);
        ggml_backend_tensor_get(tensor, ch.bytes.data(), offset, size);
        snap.chunks.push_back(std::move(ch));
        total += size;
    }
    size_t n_bytes() override {
        return total;
    }
};

static kv_snapshot capture_kv(llama_context * ctx) {
    llama_synchronize(ctx);
    kv_capture_writer w;
    get_hybrid(ctx)->get_mem_attn()->state_write(w, 0);
    return std::move(w.snap);
}

static std::vector<float> read_tensor_row_f32(ggml_tensor * t, int64_t row) {
    CHECK(t != nullptr && t->type == GGML_TYPE_F32);
    const size_t n = (size_t) t->ne[0];
    std::vector<float> out(n);
    ggml_backend_tensor_get(t, out.data(), (size_t) row * t->nb[1], n * sizeof(float));
    return out;
}

static std::vector<float> read_tensor_slice_f32(ggml_tensor * t, size_t byte_off, size_t n_floats) {
    CHECK(t != nullptr && t->type == GGML_TYPE_F32);
    std::vector<float> out(n_floats);
    ggml_backend_tensor_get(t, out.data(), byte_off, n_floats * sizeof(float));
    return out;
}

struct cmp_stats {
    bool   bit_equal = true;
    double max_abs   = 0.0;
    double nmse      = 0.0;
};

static cmp_stats compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    cmp_stats st;
    st.bit_equal = a.empty() || memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d = (double) a[i] - (double) b[i];
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        err2 += d * d;
        ref2 += (double) b[i] * (double) b[i];
    }
    st.nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    return st;
}

static void check_f32(const std::vector<float> & a, const std::vector<float> & b,
                      bool require_bit_exact, double tol_abs, double tol_nmse, const char * tag) {
    const cmp_stats st = compare_f32(a, b);
    if (require_bit_exact) {
        if (!st.bit_equal) {
            fprintf(stderr, "FAIL %s: expected bit-identical, got max_abs=%.3e nmse=%.3e\n", tag, st.max_abs, st.nmse);
            exit(1);
        }
    } else if (st.max_abs > tol_abs || st.nmse > tol_nmse) {
        fprintf(stderr, "FAIL %s: max_abs=%.3e (tol %.3e) nmse=%.3e (tol %.3e)\n",
                tag, st.max_abs, tol_abs, st.nmse, tol_nmse);
        exit(1);
    }
}

static void check_kv(const kv_snapshot & a, const kv_snapshot & b,
                     bool require_bit_exact, double tol_abs, double tol_nmse, const char * tag) {
    if (a.meta != b.meta) {
        fprintf(stderr, "FAIL %s: KV metadata mismatch (size %zu vs %zu)\n", tag, a.meta.size(), b.meta.size());
        exit(1);
    }
    CHECK(a.chunks.size() == b.chunks.size());
    for (size_t k = 0; k < a.chunks.size(); ++k) {
        CHECK(a.chunks[k].type == b.chunks[k].type);
        CHECK(a.chunks[k].bytes.size() == b.chunks[k].bytes.size());
        if (require_bit_exact) {
            if (a.chunks[k].bytes != b.chunks[k].bytes) {
                fprintf(stderr, "FAIL %s: KV tensor chunk %zu not bit-identical\n", tag, k);
                exit(1);
            }
            continue;
        }
        if (a.chunks[k].bytes == b.chunks[k].bytes) {
            continue;
        }
        std::vector<float> fa, fb;
        if (a.chunks[k].type == GGML_TYPE_F16) {
            const size_t n = a.chunks[k].bytes.size() / sizeof(ggml_fp16_t);
            fa.resize(n);
            fb.resize(n);
            const auto * pa = (const ggml_fp16_t *) a.chunks[k].bytes.data();
            const auto * pb = (const ggml_fp16_t *) b.chunks[k].bytes.data();
            // a float32 difference of 1e-7 can move a stored value by one F16 step (0.00098 between 1 and 2), which is
            // above the limits on the CPU. Up to 1 % of the values may be one step apart, any other difference counts
            size_t n_step = 0;
            for (size_t i = 0; i < n; ++i) {
                fa[i] = ggml_fp16_to_fp32(pa[i]);
                fb[i] = ggml_fp16_to_fp32(pb[i]);
                n_step += std::abs((int) pa[i] - (int) pb[i]) == 1;
            }
            if (n_step * 100 <= n) {
                for (size_t i = 0; i < n; ++i) {
                    if (std::abs((int) pa[i] - (int) pb[i]) == 1) {
                        fa[i] = fb[i];
                    }
                }
                if (n_step > 0) {
                    printf("  %s chunk %zu: %zu of %zu values one F16 step apart\n", tag, k, n_step, n);
                }
            }
        } else if (a.chunks[k].type == GGML_TYPE_F32) {
            const size_t n = a.chunks[k].bytes.size() / sizeof(float);
            fa.resize(n);
            fb.resize(n);
            memcpy(fa.data(), a.chunks[k].bytes.data(), n * sizeof(float));
            memcpy(fb.data(), b.chunks[k].bytes.data(), n * sizeof(float));
        } else {
            fprintf(stderr, "FAIL %s: unexpected KV chunk type %d\n", tag, (int) a.chunks[k].type);
            exit(1);
        }
        check_f32(fa, fb, false, tol_abs, tol_nmse, tag);
    }
}

static uint32_t logical_plane_row(const llama_memory_recurrent * mr, int32_t cell, uint32_t g, bool is_s) {
    if (mr->n_rs_seq == 0 || (is_s && mr->gdn_replay)) {
        return (uint32_t) cell;
    }
    const uint32_t K = mr->n_rs_seq + 1;
    const uint32_t plane = mr->rs_ring ? (mr->rs_base[cell] + g) % K : g;
    return plane * mr->size + (uint32_t) cell;
}

static int32_t seq0_cell(const llama_memory_recurrent * mr) {
    const int32_t c = mr->cells[0].tail;
    CHECK(c >= 0 && (uint32_t) c < mr->size);
    return c;
}

// Compare recurrent state s_l, conv cache r_l, optional gdn_replay ring/ckpt, and KV cache.
static void compare_all_state(
        llama_context * ctx_tree,
        llama_context * ctx_ref,
        uint32_t n_planes_s,
        uint32_t n_planes_r,
        bool check_replay_ring,
        uint32_t replay_slots_to_check,
        bool require_bit_exact,
        double tol_abs,
        double tol_nmse,
        const char * tag) {
    llama_synchronize(ctx_tree);
    llama_synchronize(ctx_ref);

    auto * h_t = get_hybrid(ctx_tree);
    auto * h_r = get_hybrid(ctx_ref);
    auto * mr_t = h_t->get_mem_recr();
    auto * mr_r = h_r->get_mem_recr();

    CHECK(llama_memory_seq_pos_min(ctx_tree->get_memory(), 0) == llama_memory_seq_pos_min(ctx_ref->get_memory(), 0));
    CHECK(llama_memory_seq_pos_max(ctx_tree->get_memory(), 0) == llama_memory_seq_pos_max(ctx_ref->get_memory(), 0));

    const int32_t cell_t = seq0_cell(mr_t);
    const int32_t cell_r = seq0_cell(mr_r);
    CHECK(mr_t->cells[cell_t].pos == mr_r->cells[cell_r].pos);

    int n_recr_layers = 0;
    for (size_t il = 0; il < mr_t->s_l.size(); ++il) {
        if (mr_t->s_l[il] == nullptr) {
            CHECK(mr_r->s_l[il] == nullptr);
            continue;
        }
        n_recr_layers++;
        CHECK(mr_r->s_l[il] != nullptr && mr_t->r_l[il] != nullptr && mr_r->r_l[il] != nullptr);

        for (uint32_t g = 0; g < n_planes_s; ++g) {
            const uint32_t row_t = logical_plane_row(mr_t, cell_t, g, true);
            const uint32_t row_r = logical_plane_row(mr_r, cell_r, g, true);
            const auto st = read_tensor_row_f32(mr_t->s_l[il], row_t);
            const auto sr = read_tensor_row_f32(mr_r->s_l[il], row_r);
            char sub[128];
            snprintf(sub, sizeof(sub), "%s s_l[%zu] g=%u", tag, il, g);
            check_f32(st, sr, require_bit_exact, tol_abs, tol_nmse, sub);
        }

        for (uint32_t g = 0; g < n_planes_r; ++g) {
            const uint32_t row_t = logical_plane_row(mr_t, cell_t, g, false);
            const uint32_t row_r = logical_plane_row(mr_r, cell_r, g, false);
            const auto rt = read_tensor_row_f32(mr_t->r_l[il], row_t);
            const auto rr = read_tensor_row_f32(mr_r->r_l[il], row_r);
            char sub[128];
            snprintf(sub, sizeof(sub), "%s r_l[%zu] g=%u", tag, il, g);
            check_f32(rt, rr, require_bit_exact, tol_abs, tol_nmse, sub);
        }

        if (check_replay_ring) {
            CHECK(mr_t->gdn_replay && mr_r->gdn_replay);
            CHECK(mr_t->s_ckpt_l[il] != nullptr && mr_r->s_ckpt_l[il] != nullptr);
            CHECK(mr_t->ingr_l[il] != nullptr && mr_r->ingr_l[il] != nullptr);

            const auto ct = read_tensor_row_f32(mr_t->s_ckpt_l[il], cell_t);
            const auto cr = read_tensor_row_f32(mr_r->s_ckpt_l[il], cell_r);
            char sub[128];
            snprintf(sub, sizeof(sub), "%s s_ckpt_l[%zu]", tag, il);
            check_f32(ct, cr, require_bit_exact, tol_abs, tol_nmse, sub);

            const size_t slot_floats = (size_t) (mr_t->ingr_l[il]->ne[0] / (int64_t) mr_t->n_rs_seq);
            const size_t check_floats = slot_floats * (size_t) replay_slots_to_check;
            const auto it = read_tensor_slice_f32(mr_t->ingr_l[il], (size_t) cell_t * mr_t->ingr_l[il]->nb[1], check_floats);
            const auto ir = read_tensor_slice_f32(mr_r->ingr_l[il], (size_t) cell_r * mr_r->ingr_l[il]->nb[1], check_floats);
            snprintf(sub, sizeof(sub), "%s ingr_l[%zu] (%u slots)", tag, il, replay_slots_to_check);
            check_f32(it, ir, require_bit_exact, tol_abs, tol_nmse, sub);
        }
    }
    CHECK(n_recr_layers == 2);

    const auto kv_t = capture_kv(ctx_tree);
    const auto kv_r = capture_kv(ctx_ref);
    char sub[128];
    snprintf(sub, sizeof(sub), "%s kv", tag);
    check_kv(kv_t, kv_r, require_bit_exact, tol_abs, tol_nmse, sub);
}

static std::vector<llama_token> make_seq_tokens(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dis(1, (int) TEST_N_VOCAB - 1);
    std::vector<llama_token> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = (llama_token) dis(rng);
    }
    return out;
}

// 12-column DFS pre-order branching tree (depth <= 4, max live states = 2):
//   col:     0  1  2  3  4  5  6  7  8  9 10 11
//   parent: -1  0  1  2  1  4  5  0  7  8  7 10
//   depth:   0  1  2  3  2  3  4  1  2  3  2  3
static const std::vector<int32_t> TREE12_PARENT = { -1, 0, 1, 2, 1, 4, 5, 0, 7, 8, 7, 10 };

// 10-column prefix of TREE12_PARENT (for t_tree0 = 2 in a 12-token ubatch):
static const std::vector<int32_t> TREE10_PARENT = { -1, 0, 1, 2, 1, 4, 5, 0, 7, 8 };

static std::vector<llama_token> extract_path_tokens(
        const std::vector<llama_token> & tree_toks,
        const std::vector<int32_t> & path_cols) {
    std::vector<llama_token> out;
    out.reserve(path_cols.size());
    for (int32_t c : path_cols) {
        out.push_back(tree_toks[(size_t) c]);
    }
    return out;
}

// Tier 1 (CPU bit-exact):
// (a) Same-width chain-shaped tree vs real chain verify across all 4 rollback modes.
// (b) 12-col branching tree committed to n = 1, 2, 3, 4, 5 (including non-chain branches
//     and above-root conv taps) vs 12-token real chain rolled back by (12 - n) tokens.
// Because both decodes run with identical batch widths, CPU matmuls take the exact same
// microkernel on every ISA, so s_l, r_l, ingr_l, s_ckpt_l, KV, and logits must be
// strictly bit-identical (memcmp == 0).
static void run_cpu_bit_exact_suite(llama_model * model) {
    const auto prefix_toks = make_seq_tokens(5, 101);
    const auto tree_toks   = make_seq_tokens(12, 202);
    const auto tail_toks   = make_seq_tokens(3, 303);

    // (a) 4-col chain-shaped tree vs 4-token chain verify in all 4 rollback modes
    const std::vector<int32_t> chain4_parent = { -1, 0, 1, 2 };
    const std::vector<int32_t> chain4_path   = { 0, 1, 2, 3 };
    const std::vector<llama_token> chain4_toks(tree_toks.begin(), tree_toks.begin() + 4);

    struct mode_cfg {
        const char * name;
        uint32_t     n_rs_seq;
        bool         gdn_replay;
        const char * rs_ring_env;
        uint32_t     planes_s;
        uint32_t     planes_r;
        bool         check_replay;
    };
    const mode_cfg modes[] = {
        { "bitexact-chain4-nrs0",   0, false, nullptr, 1, 1, false },
        { "bitexact-chain4-ring",   4, false, "1",     5, 5, false },
        { "bitexact-chain4-replay", 3, true,  nullptr, 1, 4, true  },
        { "bitexact-chain4-shift",  4, false, "0",     4, 4, false },
    };

    for (const auto & m : modes) {
        scoped_env env_ring("LLAMA_RS_RING", m.rs_ring_env);
        auto ctx_t = make_ctx(model, false, m.n_rs_seq, m.gdn_replay);
        auto ctx_r = make_ctx(model, false, m.n_rs_seq, m.gdn_replay);

        CHECK(llama_tree1seq_unsupported(ctx_t.get()) == nullptr);
        CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
        CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

        std::vector<std::vector<float>> lg_t, lg_r;
        CHECK(decode_tree_batch(ctx_t.get(), {}, chain4_toks, chain4_parent, 5, &lg_t));
        CHECK(decode_seq_batch(ctx_r.get(), chain4_toks, 5, true, &lg_r));
        for (size_t d = 0; d < 4; ++d) {
            check_f32(lg_t[d], lg_r[d], true, 0.0, 0.0, m.name);
        }

        CHECK(llama_tree1seq_commit(ctx_t.get(), 0, chain4_path.data(), 4));
        compare_all_state(ctx_t.get(), ctx_r.get(), m.planes_s, m.planes_r,
                m.check_replay, m.check_replay ? 3u : 0u, true, 0.0, 0.0, m.name);

        std::vector<std::vector<float>> cont_t, cont_r;
        CHECK(decode_seq_batch(ctx_t.get(), tail_toks, 9, true, &cont_t));
        CHECK(decode_seq_batch(ctx_r.get(), tail_toks, 9, true, &cont_r));
        for (size_t i = 0; i < tail_toks.size(); ++i) {
            check_f32(cont_t[i], cont_r[i], true, 0.0, 0.0, m.name);
        }
    }

    // (b) 12-col branching tree vs 12-token chain rolled back to exact accepted path:
    // tests non-chain branches and above-root conv taps (n = 1, 2, 3, 4, 5) strictly bit-identical!
    const std::vector<std::vector<int32_t>> paths = {
        { 0 },               // n = 1: 2 above-root conv taps
        { 0, 7 },            // n = 2: non-chain branch off root, 1 above-root tap
        { 0, 7, 8 },         // n = 3: non-chain branch, 0 above-root taps
        { 0, 1, 4, 5 },      // n = 4: non-chain branch diverging at col 1
        { 0, 1, 4, 5, 6 },   // n = 5: depth-4 non-chain branch
    };
    {
        scoped_env env_ring("LLAMA_RS_RING", "1");
        const uint32_t n_rs = 16; // K_all = 17: retains all 5 prefix + 12 padded chain snapshots without wrap overwrite
        for (const auto & path : paths) {
            const int32_t n = (int32_t) path.size();
            auto path_toks = extract_path_tokens(tree_toks, path);

            // Pad chain to 12 tokens so both tree and chain run with exact same batch width = 12.
            std::vector<llama_token> chain12 = path_toks;
            while (chain12.size() < 12) {
                chain12.push_back((llama_token) ((chain12.size() * 13 + 7) % (TEST_N_VOCAB - 1) + 1));
            }

            auto ctx_t = make_ctx(model, false, n_rs, false);
            auto ctx_r = make_ctx(model, false, n_rs, false);

            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            std::vector<std::vector<float>> lg_t, lg_r;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, &lg_t));
            CHECK(decode_seq_batch(ctx_r.get(), chain12, 5, true, &lg_r));

            char tag[64];
            snprintf(tag, sizeof(tag), "bitexact-branch12-n%d", n);
            for (int32_t d = 0; d < n; ++d) {
                check_f32(lg_t[(size_t) path[(size_t) d]], lg_r[(size_t) d], true, 0.0, 0.0, tag);
            }

            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), n));
            // Roll back the 12 - n padding tokens on ctx_r and verify head state + preserved ring planes!
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 5 + n, -1));

            // Compare all valid planes: n accepted + 5 prefix = min(5 + n, n_rs + 1) planes!
            // Note: on ctx_r, seq_rm set rs_idx = 12 - n (pending rollback), so compare logical planes
            // using rs_idx offset on ctx_r, then decode tail_toks on both and compare bit-identically.
            auto * mr_t = get_hybrid(ctx_t.get())->get_mem_recr();
            auto * mr_r = get_hybrid(ctx_r.get())->get_mem_recr();
            llama_synchronize(ctx_t.get());
            llama_synchronize(ctx_r.get());

            const int32_t cell_t = seq0_cell(mr_t);
            const int32_t cell_r = seq0_cell(mr_r);
            const uint32_t K = n_rs + 1;
            const uint32_t check_planes = (uint32_t) (n + 5); // n accepted + all 5 preserved prefix planes
            // the older states it may go back to: as many as after a chain of the accepted tokens alone. ctx_r has one less,
            // its 12 - n padding tokens pushed the state before the first token out of the ring
            auto ctx_p = make_ctx(model, false, n_rs, false);
            CHECK(decode_seq_batch(ctx_p.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_p.get(), path_toks, 5, true));
            CHECK(get_hybrid(ctx_p.get())->get_mem_recr()->rs_valid[0] == 5u + (uint32_t) n);
            CHECK(mr_t->rs_valid[0] == 5u + (uint32_t) n);
            CHECK(mr_r->rs_idx[0] == (uint32_t) (12 - n));

            for (size_t il = 0; il < mr_t->s_l.size(); ++il) {
                if (mr_t->s_l[il] == nullptr) {
                    continue;
                }
                for (uint32_t g = 0; g < check_planes; ++g) {
                    const uint32_t pt = (mr_t->rs_base[cell_t] + g) % K;
                    const uint32_t pr = (mr_r->rs_base[cell_r] + mr_r->rs_idx[0] + g) % K;
                    check_f32(read_tensor_row_f32(mr_t->s_l[il], pt * mr_t->size + cell_t),
                              read_tensor_row_f32(mr_r->s_l[il], pr * mr_r->size + cell_r),
                              true, 0.0, 0.0, tag);
                    check_f32(read_tensor_row_f32(mr_t->r_l[il], pt * mr_t->size + cell_t),
                              read_tensor_row_f32(mr_r->r_l[il], pr * mr_r->size + cell_r),
                              true, 0.0, 0.0, tag);
                }
            }
            // the oldest state counted, the one before the first token: only the plain chain still has it
            auto * mr_p = get_hybrid(ctx_p.get())->get_mem_recr();
            llama_synchronize(ctx_p.get());
            const int32_t cell_p = seq0_cell(mr_p);
            for (size_t il = 0; il < mr_t->s_l.size(); ++il) {
                if (mr_t->s_l[il] == nullptr) {
                    continue;
                }
                const uint32_t pt = (mr_t->rs_base[cell_t] + check_planes) % K;
                const uint32_t pp = (mr_p->rs_base[cell_p] + check_planes) % K;
                check_f32(read_tensor_row_f32(mr_t->s_l[il], pt * mr_t->size + cell_t),
                          read_tensor_row_f32(mr_p->s_l[il], pp * mr_p->size + cell_p), true, 0.0, 0.0, tag);
                check_f32(read_tensor_row_f32(mr_t->r_l[il], pt * mr_t->size + cell_t),
                          read_tensor_row_f32(mr_p->r_l[il], pp * mr_p->size + cell_p), true, 0.0, 0.0, tag);
            }
            check_kv(capture_kv(ctx_t.get()), capture_kv(ctx_r.get()), true, 0.0, 0.0, tag);

            // Continued decode after commit (also proves ctx_r's rolled-back state matches ctx_t's committed state)
            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), tail_toks, 5 + n, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), tail_toks, 5 + n, true, &cont_r));
            for (size_t i = 0; i < tail_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], true, 0.0, 0.0, tag);
            }
        }
    }

    printf("  cpu bit-exact suite: ok (4 modes chain4 + 5 branching paths incl. above-root taps)\n");
}

// Limits of run_full_matrix on a card. The digits differ there without any tree: a chain of 1 to 3 tokens runs in other
// kernels than one of 4 and more, and the cells of a branched path are summed in another order. Largest seen on a 3090:
// 0.0176 and nmse 0.000016. The smallest of the faults in run_sibling_suite, one token one position too high: 0.060, 0.00024
static constexpr double MATRIX_ABS_CARD  = 0.04;
static constexpr double MATRIX_NMSE_CARD = 0.00004;

// The columns beside the accepted path must not reach it: two trees that differ only in the tokens of the other columns
// give the same bits for the path, for what a commit keeps and for the tokens after it. Not a matter of rounding, so exact
// on the card as well. The path then differs from a chain only by the order of its cells, which moves the last digits
static void run_sibling_suite(llama_model * model, bool is_gpu, const char * dev_label) {
    const auto prefix_toks = make_seq_tokens(5, 401);
    const auto tail_toks   = make_seq_tokens(2, 603);
    const auto tree_a      = make_seq_tokens(12, 502);
    const auto other       = make_seq_tokens(12, 911);
    for (const auto & path : std::vector<std::vector<int32_t>> { { 0, 1, 2, 3 }, { 0, 7, 8 }, { 0, 1, 4, 5 } }) {
        const int32_t n = (int32_t) path.size();
        auto tree_b = other;
        for (const int32_t c : path) {
            tree_b[(size_t) c] = tree_a[(size_t) c];
        }
        auto ctx_a = make_ctx(model, is_gpu, 4, false);
        auto ctx_b = make_ctx(model, is_gpu, 4, false);
        std::vector<std::vector<float>> lg_a, lg_b;
        CHECK(decode_seq_batch(ctx_a.get(), prefix_toks, 0, false));
        CHECK(decode_seq_batch(ctx_b.get(), prefix_toks, 0, false));
        CHECK(decode_tree_batch(ctx_a.get(), {}, tree_a, TREE12_PARENT, 5, &lg_a));
        CHECK(decode_tree_batch(ctx_b.get(), {}, tree_b, TREE12_PARENT, 5, &lg_b));
        char tag[96];
        snprintf(tag, sizeof(tag), "%s-siblings-n%d-to-%d", dev_label, n, path.back());
        std::vector<bool> on(12, false);
        for (const int32_t c : path) {
            on[(size_t) c] = true;
            check_f32(lg_a[(size_t) c], lg_b[(size_t) c], true, 0.0, 0.0, tag);
        }
        // the test can tell: every column with another token gives other logits
        for (size_t c = 0; c < 12; ++c) {
            CHECK(on[c] || compare_f32(lg_a[c], lg_b[c]).max_abs > MATRIX_ABS_CARD);
        }
        CHECK(llama_tree1seq_commit(ctx_a.get(), 0, path.data(), n));
        CHECK(llama_tree1seq_commit(ctx_b.get(), 0, path.data(), n));
        compare_all_state(ctx_a.get(), ctx_b.get(), 1, 1, false, 0, true, 0.0, 0.0, tag);
        CHECK(decode_seq_batch(ctx_a.get(), tail_toks, 5 + n, true, &lg_a));
        CHECK(decode_seq_batch(ctx_b.get(), tail_toks, 5 + n, true, &lg_b));
        for (size_t i = 0; i < tail_toks.size(); ++i) {
            check_f32(lg_a[i], lg_b[i], true, 0.0, 0.0, tag);
        }
        // how far the path is from a chain of the same width
        auto chain = extract_path_tokens(tree_a, path);
        chain.resize(12, 7);
        auto ctx_c = make_ctx(model, is_gpu, 4, false);
        auto ctx_t = make_ctx(model, is_gpu, 4, false);
        std::vector<std::vector<float>> lg_c, lg_t;
        CHECK(decode_seq_batch(ctx_c.get(), prefix_toks, 0, false));
        CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
        CHECK(decode_seq_batch(ctx_c.get(), chain, 5, true, &lg_c));
        CHECK(decode_tree_batch(ctx_t.get(), {}, tree_a, TREE12_PARENT, 5, &lg_t));
        double d = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            d = std::max(d, compare_f32(lg_t[(size_t) path[(size_t) i]], lg_c[(size_t) i]).max_abs);
        }
        CHECK(path.back() != 3 || d == 0.0); // the path lies in the cells of a chain: the same bits
        printf("  %s: the other columns do not reach the path; from a chain of 12: %.7f\n", tag, d);
    }

    // what a fault on the path 0, 1, 4, 5 does to the logits of column 5: a wrong parent (2 = another column at the same
    // position, 1 = its grandparent, so a token is missing) or column 4 at a position one too high. The limits of
    // run_full_matrix must catch each
    const auto last = [&](const int32_t parent5, const int32_t shift_col) {
        auto parent = TREE12_PARENT;
        parent[5] = parent5;
        parent[6] = 1; // column 6 hangs on 5 otherwise and would change its depth too
        pos_fault fault;
        auto ctx = make_ctx(model, is_gpu, 4, false, 1, false, &fault);
        std::vector<std::vector<float>> lg;
        CHECK(decode_seq_batch(ctx.get(), prefix_toks, 0, false));
        fault.row    = shift_col;
        fault.n_rows = 12;
        CHECK(decode_tree_batch(ctx.get(), {}, tree_a, parent, 5, &lg));
        CHECK(fault.n_done == (shift_col >= 0 ? 1 : 0));
        return lg[5];
    };
    const auto right = last(4, -1);
    const struct { const char * what; int32_t parent5, shift_col; } faults[] = {
        { "parent 2 instead of 4", 2, -1 }, { "parent 1 instead of 4", 1, -1 }, { "column 4 one position too high", 4, 4 },
    };
    for (const auto & f : faults) {
        const auto st = compare_f32(last(f.parent5, f.shift_col), right);
        printf("  %s fault, %s: off by %.5f, nmse %.7f\n", dev_label, f.what, st.max_abs, st.nmse);
        CHECK(st.max_abs > MATRIX_ABS_CARD && st.nmse > MATRIX_NMSE_CARD);
    }
}

// Tier 2 (CPU and optional GPU): full rollback-mode matrix comparing 12-col branching tree +
// llama_tree1seq_commit directly against real n-token chain verify (n = 1..5).
static void run_full_matrix(llama_model * model, bool is_gpu, const char * dev_label) {
    const double tol_abs  = is_gpu ? MATRIX_ABS_CARD  : 1e-4;
    const double tol_nmse = is_gpu ? MATRIX_NMSE_CARD : 1e-10;

    const auto prefix_toks = make_seq_tokens(5, 401);
    const auto tree_toks   = make_seq_tokens(12, 502);
    const auto tail_toks   = make_seq_tokens(2, 603);
    const auto alt_toks    = make_seq_tokens(2, 704);

    // Case A: n_rs_seq = 0 (prefix P = 5 with n = 1, 2, 3, 4, plus fresh P = 0)
    {
        const std::vector<std::vector<int32_t>> paths = {
            { 0 },
            { 0, 7 },
            { 0, 7, 8 },
            { 0, 1, 4, 5 },
        };
        for (uint32_t P : { 0u, 5u }) {
            for (const auto & path : paths) {
                if (P == 0 && path.size() != 3) {
                    continue;
                }
                const int32_t n = (int32_t) path.size();
                auto path_toks = extract_path_tokens(tree_toks, path);

                auto ctx_t = make_ctx(model, is_gpu, 0, false);
                auto ctx_r = make_ctx(model, is_gpu, 0, false);
                CHECK(llama_tree1seq_unsupported(ctx_t.get()) == nullptr);

                if (P > 0) {
                    CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
                    CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));
                }

                std::vector<std::vector<float>> lg_t, lg_r;
                CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, (llama_pos) P, &lg_t));
                CHECK(decode_seq_batch(ctx_r.get(), path_toks, (llama_pos) P, true, &lg_r));

                char tag[96];
                snprintf(tag, sizeof(tag), "%s-caseA-nrs0-P%u-n%d", dev_label, P, n);
                for (int32_t d = 0; d < n; ++d) {
                    check_f32(lg_t[(size_t) path[(size_t) d]], lg_r[(size_t) d], false, tol_abs, tol_nmse, tag);
                }

                CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), n));
                compare_all_state(ctx_t.get(), ctx_r.get(), 1, 1, false, 0, false, tol_abs, tol_nmse, tag);

                std::vector<std::vector<float>> cont_t, cont_r;
                CHECK(decode_seq_batch(ctx_t.get(), tail_toks, (llama_pos) P + n, true, &cont_t));
                CHECK(decode_seq_batch(ctx_r.get(), tail_toks, (llama_pos) P + n, true, &cont_r));
                for (size_t i = 0; i < tail_toks.size(); ++i) {
                    check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
                }
            }
        }
    }

    // Case B: t_tree0 = 2 (2 chain prefix tokens + 10 tree columns in ONE ubatch, need_s_base = true)
    {
        const std::vector<llama_token> p3(prefix_toks.begin(), prefix_toks.begin() + 3);
        const std::vector<llama_token> ub_pref(prefix_toks.begin() + 3, prefix_toks.begin() + 5);
        const std::vector<llama_token> tree10(tree_toks.begin(), tree_toks.begin() + 10);
        const std::vector<std::vector<int32_t>> paths = { { 0 }, { 0, 7 }, { 0, 7, 8 } };

        for (const auto & path : paths) {
            const int32_t n = (int32_t) path.size();
            auto path_toks = extract_path_tokens(tree10, path);
            std::vector<llama_token> chain_all = ub_pref;
            chain_all.insert(chain_all.end(), path_toks.begin(), path_toks.end());

            auto ctx_t = make_ctx(model, is_gpu, 0, false);
            auto ctx_r = make_ctx(model, is_gpu, 0, false);
            CHECK(decode_seq_batch(ctx_t.get(), p3, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), p3, 0, false));

            std::vector<std::vector<float>> lg_t, lg_r;
            CHECK(decode_tree_batch(ctx_t.get(), ub_pref, tree10, TREE10_PARENT, 3, &lg_t));
            CHECK(decode_seq_batch(ctx_r.get(), chain_all, 3, true, &lg_r));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseB-ttree2-n%d", dev_label, n);
            for (int32_t d = 0; d < n; ++d) {
                check_f32(lg_t[(size_t) path[(size_t) d]], lg_r[(size_t) (2 + d)], false, tol_abs, tol_nmse, tag);
            }

            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), n));
            compare_all_state(ctx_t.get(), ctx_r.get(), 1, 1, false, 0, false, tol_abs, tol_nmse, tag);

            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), tail_toks, 5 + n, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), tail_toks, 5 + n, true, &cont_r));
            for (size_t i = 0; i < tail_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }
    }

    // Case C: rs_ring (n_rs_seq = 4, K_all = 5):
    //   C1: preserve_ring (n = 2 < K_all), verify all 5 ring planes + rollback 3 tokens across tree boundary
    //   C2: pending pre-tree rollback (rs_idx = 2) + tree verify + commit n = 2 (ring wrap-around)
    //   C3: ring fill (n = 5 == K_all, preserve_ring = false), verify all 5 ring planes
    {
        scoped_env env_ring("LLAMA_RS_RING", "1");
        const uint32_t n_rs = 4;

        // C1: preserve_ring + rollback before tree boundary
        {
            const std::vector<int32_t> path = { 0, 7 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, false);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, false);
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->rs_ring);

            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 5, true, nullptr));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 2));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseC1-ring-preserve", dev_label);
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->rs_valid[0] == n_rs);
            compare_all_state(ctx_t.get(), ctx_r.get(), n_rs + 1, n_rs + 1, false, 0, false, tol_abs, tol_nmse, tag);

            // Roll back 3 tokens (past the 2 committed tree tokens into preserved prefix plane!)
            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 4, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 4, -1));

            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), alt_toks, 4, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), alt_toks, 4, true, &cont_r));
            for (size_t i = 0; i < alt_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }

        // C2: pre-tree rollback (rs_idx = 2) -> tree verify + commit (ring base wrap-around)
        {
            const std::vector<int32_t> path = { 0, 7 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, false);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, false);
            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            // Roll back 2 tokens (head moves from pos 4 to pos 2; rs_idx = 2, rs_valid = 2)
            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 3, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 3, -1));

            std::vector<std::vector<float>> lg_t, lg_r;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 3, &lg_t));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 3, true, &lg_r));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseC2-ring-wrap", dev_label);
            for (size_t d = 0; d < path.size(); ++d) {
                check_f32(lg_t[(size_t) path[d]], lg_r[d], false, tol_abs, tol_nmse, tag);
            }

            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 2));
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->rs_valid[0] == n_rs);
            compare_all_state(ctx_t.get(), ctx_r.get(), n_rs + 1, n_rs + 1, false, 0, false, tol_abs, tol_nmse, tag);

            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), tail_toks, 5, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), tail_toks, 5, true, &cont_r));
            for (size_t i = 0; i < tail_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }

        // C3: ring fill (n = 5 == K_all -> preserve_ring = false)
        {
            const std::vector<int32_t> path = { 0, 1, 4, 5, 6 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, false);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, false);
            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 5, true, nullptr));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 5));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseC3-ring-fill", dev_label);
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->rs_valid[0] == n_rs);
            compare_all_state(ctx_t.get(), ctx_r.get(), n_rs + 1, n_rs + 1, false, 0, false, tol_abs, tol_nmse, tag);
        }
    }

    // Case D: gdn_replay (n_rs_seq = 3):
    //   D1: n = 2 <= n_rs_seq (ckpt = s_base), verify s_l, r_l[0..1], s_ckpt == pre-tree s_l, KV,
    //       and post-commit rollback of 1 token + next decode
    //   D2: n = 4 > n_rs_seq (ckpt from gdn_rep checkpoint block), verify s_l, r_l[0..3],
    //       s_ckpt_l, ingr_l (all 3 slots), KV, and post-commit rollback of 3 tokens
    //   D3: pending pre-tree rollback (replay_len = 2 -> need_s_base = true) + tree verify + commit n = 4
    {
        const uint32_t n_rs = 3;

        // D1: n = 2 <= n_rs_seq
        {
            const std::vector<int32_t> path = { 0, 7 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, true);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, true);
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->gdn_replay);

            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            // Snapshot pre-tree s_l on ctx_t to verify s_ckpt_l == s_base after commit!
            llama_synchronize(ctx_t.get());
            auto * mr_t = get_hybrid(ctx_t.get())->get_mem_recr();
            std::vector<std::vector<float>> pre_s(mr_t->s_l.size());
            const int32_t cell_pre = seq0_cell(mr_t);
            for (size_t il = 0; il < mr_t->s_l.size(); ++il) {
                if (mr_t->s_l[il] != nullptr) {
                    pre_s[il] = read_tensor_row_f32(mr_t->s_l[il], cell_pre);
                }
            }

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 5, true, nullptr));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 2));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseD1-replay-short", dev_label);
            CHECK(mr_t->ckpt_span[0] == 2u && mr_t->rs_valid[0] == 1u && mr_t->replay_len[0] == 0u);
            compare_all_state(ctx_t.get(), ctx_r.get(), 1, 2, false, 0, false, tol_abs, tol_nmse, tag);
            for (size_t il = 0; il < mr_t->s_ckpt_l.size(); ++il) {
                if (mr_t->s_ckpt_l[il] != nullptr) {
                    check_f32(read_tensor_row_f32(mr_t->s_ckpt_l[il], seq0_cell(mr_t)), pre_s[il], false, tol_abs, tol_nmse, tag);
                }
            }

            // Post-commit rollback of 1 token exercises gdn_replay from the committed s_ckpt + ingr_l!
            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 6, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 6, -1));
            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), alt_toks, 6, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), alt_toks, 6, true, &cont_r));
            for (size_t i = 0; i < alt_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }

        // D2: n = 4 > n_rs_seq (exercises gdn_rep checkpoint block + full ingr_l ring replacement)
        {
            const std::vector<int32_t> path = { 0, 1, 4, 5 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, true);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, true);
            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 5, true, nullptr));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 4));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseD2-replay-long", dev_label);
            auto * mr_t = get_hybrid(ctx_t.get())->get_mem_recr();
            CHECK(mr_t->ckpt_span[0] == n_rs && mr_t->rs_valid[0] == n_rs && mr_t->replay_len[0] == 0u);
            compare_all_state(ctx_t.get(), ctx_r.get(), 1, n_rs + 1, true, n_rs, false, tol_abs, tol_nmse, tag);

            // Roll back all 3 retained tokens to verify checkpoint + ring replay matches chain!
            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 6, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 6, -1));
            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), alt_toks, 6, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), alt_toks, 6, true, &cont_r));
            for (size_t i = 0; i < alt_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }

        // D3: pre-tree rollback (replay_len = 2 -> need_s_base = true) + tree verify + commit n = 4
        {
            const std::vector<int32_t> path = { 0, 1, 4, 5 };
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, true);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, true);
            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 3, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 3, -1));
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->replay_len[0] == 2u);

            std::vector<std::vector<float>> lg_t, lg_r;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 3, &lg_t));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 3, true, &lg_r));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseD3-replay-prerb", dev_label);
            for (size_t d = 0; d < path.size(); ++d) {
                check_f32(lg_t[(size_t) path[d]], lg_r[d], false, tol_abs, tol_nmse, tag);
            }

            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), 4));
            compare_all_state(ctx_t.get(), ctx_r.get(), 1, n_rs + 1, true, n_rs, false, tol_abs, tol_nmse, tag);

            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 5, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 5, -1));
            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), alt_toks, 5, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), alt_toks, 5, true, &cont_r));
            for (size_t i = 0; i < alt_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }
    }

    // Case E: shift mode (LLAMA_RS_RING=0, n_rs_seq = 4, gdn_replay = false)
    {
        scoped_env env_ring("LLAMA_RS_RING", "0");
        const uint32_t n_rs = 4;
        const std::vector<std::vector<int32_t>> paths = { { 0, 7 }, { 0, 1, 4, 5 } };

        for (const auto & path : paths) {
            const int32_t n = (int32_t) path.size();
            auto path_toks = extract_path_tokens(tree_toks, path);

            auto ctx_t = make_ctx(model, is_gpu, n_rs, false);
            auto ctx_r = make_ctx(model, is_gpu, n_rs, false);
            CHECK(!get_hybrid(ctx_t.get())->get_mem_recr()->rs_ring);
            CHECK(!get_hybrid(ctx_t.get())->get_mem_recr()->gdn_replay);

            CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
            CHECK(decode_seq_batch(ctx_r.get(), path_toks, 5, true, nullptr));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), n));

            char tag[96];
            snprintf(tag, sizeof(tag), "%s-caseE-shift-n%d", dev_label, n);
            CHECK(get_hybrid(ctx_t.get())->get_mem_recr()->rs_valid[0] == (uint32_t) (n - 1));
            compare_all_state(ctx_t.get(), ctx_r.get(), (uint32_t) n, (uint32_t) n, false, 0, false, tol_abs, tol_nmse, tag);

            // Roll back n - 1 tokens in shift mode
            CHECK(llama_memory_seq_rm(ctx_t->get_memory(), 0, 6, -1));
            CHECK(llama_memory_seq_rm(ctx_r->get_memory(), 0, 6, -1));
            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), alt_toks, 6, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), alt_toks, 6, true, &cont_r));
            for (size_t i = 0; i < alt_toks.size(); ++i) {
                check_f32(cont_t[i], cont_r[i], false, tol_abs, tol_nmse, tag);
            }
        }
    }

    // Case F: negative control (committing a different branch must measurably differ)
    {
        const std::vector<int32_t> path_a = { 0, 1, 4, 5 };
        const std::vector<int32_t> path_b = { 0, 7, 8, 9 };
        auto toks_b = extract_path_tokens(tree_toks, path_b);

        auto ctx_t = make_ctx(model, is_gpu, 0, false);
        auto ctx_r = make_ctx(model, is_gpu, 0, false);
        CHECK(decode_seq_batch(ctx_t.get(), prefix_toks, 0, false));
        CHECK(decode_seq_batch(ctx_r.get(), prefix_toks, 0, false));

        CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, TREE12_PARENT, 5, nullptr));
        CHECK(decode_seq_batch(ctx_r.get(), toks_b, 5, true, nullptr));
        CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path_a.data(), 4));

        std::vector<std::vector<float>> cont_t, cont_r;
        CHECK(decode_seq_batch(ctx_t.get(), tail_toks, 9, true, &cont_t));
        CHECK(decode_seq_batch(ctx_r.get(), tail_toks, 9, true, &cont_r));
        const cmp_stats st = compare_f32(cont_t[0], cont_r[0]);
        CHECK(st.max_abs > 1e-3);
    }

    printf("  %s full rollback matrix: ok (cases A-F)\n", dev_label);
}

// Build a 40-node BFS binary tree: depth = 5 <= GGML_TREE1SEQ_MAX_DEPTH (8),
// n_cols = 40 <= GGML_TREE1SEQ_MAX_COLS (64), peak live states = 11 > GGML_TREE1SEQ_MAX_LIVE (10).
static std::vector<int32_t> make_bfs40_overflow_parent() {
    std::vector<int32_t> p(40, -1);
    for (int32_t c = 1; c < 40; ++c) {
        p[(size_t) c] = (c - 1) / 2;
    }
    return p;
}

static void run_refusal_and_planning_suite(llama_model * model, ggml_backend_dev_t gpu_dev) {
    // 1. n_seq_max > 1 must be refused by llama_tree1seq_unsupported and llama_tree1seq_set
    {
        auto ctx2 = make_ctx(model, false, 4, false, /*n_seq_max=*/ 2);
        const char * why = llama_tree1seq_unsupported(ctx2.get());
        CHECK(why != nullptr);
        CHECK(!llama_tree1seq_set(ctx2.get(), 0, TREE12_PARENT.data(), (int32_t) TREE12_PARENT.size()));
    }

    // 1b. replay as it is by default, with one state a sequence, must be refused (the replay cases of this file ask for two)
    {
        scoped_env env_tree("LLAMA_TREE1SEQ", nullptr);
        scoped_env env_def("LLAMA_DEFAULTS", nullptr);
        auto ctx1 = make_ctx(model, false, 4, true, 1, /*one_state=*/ true);
        CHECK(get_hybrid(ctx1.get())->get_mem_recr()->gdn_replay_one);
        CHECK(llama_tree1seq_unsupported(ctx1.get()) != nullptr);
        CHECK(!llama_tree1seq_set(ctx1.get(), 0, TREE12_PARENT.data(), (int32_t) TREE12_PARENT.size()));
    }

    // 2. Depth > GGML_TREE1SEQ_MAX_DEPTH (8) must be refused at arm time (depth 8 accepted, depth 9 refused)
    {
        auto ctx1 = make_ctx(model, false, 0, false, 1);
        std::vector<int32_t> chain_d8(GGML_TREE1SEQ_MAX_DEPTH + 1);
        chain_d8[0] = -1;
        for (int32_t c = 1; c <= GGML_TREE1SEQ_MAX_DEPTH; ++c) {
            chain_d8[(size_t) c] = c - 1;
        }
        CHECK(llama_tree1seq_set(ctx1.get(), 0, chain_d8.data(), (int32_t) chain_d8.size()));

        std::vector<int32_t> chain_d9(GGML_TREE1SEQ_MAX_DEPTH + 2);
        chain_d9[0] = -1;
        for (int32_t c = 1; c <= GGML_TREE1SEQ_MAX_DEPTH + 1; ++c) {
            chain_d9[(size_t) c] = c - 1;
        }
        CHECK(!llama_tree1seq_set(ctx1.get(), 0, chain_d9.data(), (int32_t) chain_d9.size()));
    }

    // 3. > GGML_TREE1SEQ_MAX_LIVE (10) live states must be refused at arm time
    {
        auto bfs40 = make_bfs40_overflow_parent();
        CHECK(!ggml_tree1seq_plan_slots(bfs40.data(), (int32_t) bfs40.size(), GGML_TREE1SEQ_MAX_LIVE, nullptr, nullptr));
        auto ctx1 = make_ctx(model, false, 0, false, 1);
        CHECK(!llama_tree1seq_set(ctx1.get(), 0, bfs40.data(), (int32_t) bfs40.size()));
    }

    // 4. Armed sequence appearing in a multi-sequence ubatch must fail loudly in find_slot (no silent chain run)
    {
        auto ctx1 = make_ctx(model, false, 0, false, 1);
        const std::vector<int32_t> small_tree = { -1, 0, 0 };
        CHECK(llama_tree1seq_set(ctx1.get(), 0, small_tree.data(), 3));
        auto * mr = get_hybrid(ctx1.get())->get_mem_recr();

        llama_seq_id s0_arr[1] = { 0 };
        llama_seq_id s1_arr[1] = { 1 };
        llama_seq_id shared_arr[2] = { 0, 1 };
        llama_pos    pos_arr[6] = { 0, 1, 1, 0, 1, 1 };

        // Case 4a: two distinct sequences in one ubatch (n_seqs = 2)
        int32_t n_sid_a[6] = { 1, 1, 1, 1, 1, 1 };
        llama_seq_id * sid_a[6] = { s0_arr, s0_arr, s0_arr, s1_arr, s1_arr, s1_arr };
        llama_ubatch ub_a = {};
        ub_a.b_equal_seqs = true;
        ub_a.n_tokens     = 6;
        ub_a.n_seq_tokens = 3;
        ub_a.n_seqs       = 2;
        ub_a.n_seqs_unq   = 2;
        ub_a.pos          = pos_arr;
        ub_a.n_seq_id     = n_sid_a;
        ub_a.seq_id       = sid_a;
        CHECK(!mr->find_slot(ub_a, /*dry_run=*/ true));

        // Case 4b: shared-sequence token containing the armed sequence (n_seq_id[0] == 2)
        int32_t n_sid_b[3] = { 2, 1, 1 };
        llama_seq_id * sid_b[3] = { shared_arr, s0_arr, s0_arr };
        llama_ubatch ub_b = {};
        ub_b.b_equal_seqs = true;
        ub_b.n_tokens     = 3;
        ub_b.n_seq_tokens = 3;
        ub_b.n_seqs       = 1;
        ub_b.n_seqs_unq   = 2;
        ub_b.pos          = pos_arr;
        ub_b.n_seq_id     = n_sid_b;
        ub_b.seq_id       = sid_b;
        CHECK(!mr->find_slot(ub_b, /*dry_run=*/ true));
    }

    // 5. Staging memory planning: 0 extra bytes when LLAMA_TREE1SEQ is off; reserved upfront when LLAMA_TREE1SEQ=1
    {
        auto sum_bytes = [](const std::map<ggml_backend_buffer_type_t, size_t> & m) {
            size_t s = 0;
            for (const auto & [_, v] : m) {
                s += v;
            }
            return s;
        };

        size_t bytes_off = 0;
        {
            scoped_env e0("LLAMA_TREE1SEQ", "0");
            auto ctx0 = make_ctx(model, false, 0, false, 1);
            bytes_off = sum_bytes(get_hybrid(ctx0.get())->get_mem_recr()->memory_breakdown());
        }
        size_t bytes_on = 0;
        {
            scoped_env e1("LLAMA_TREE1SEQ", "1");
            scoped_env ec("LLAMA_TREE1SEQ_COLS", "16");
            auto ctx1 = make_ctx(model, false, 0, false, 1);
            bytes_on = sum_bytes(get_hybrid(ctx1.get())->get_mem_recr()->memory_breakdown());
        }
        CHECK(bytes_on > bytes_off);
    }

    // 6. GPU direct op refusal when tree needs > GGML_TREE1SEQ_MAX_LIVE slots (host pre-launch guard)
    if (gpu_dev != nullptr) {
        ggml_backend_ptr backend(ggml_backend_dev_init(gpu_dev, nullptr));
        CHECK(backend != nullptr);

        const int64_t sv = 16;
        const int64_t hv = 2;
        const int64_t nt = 40;
        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr gctx(ggml_init(gp));
        CHECK(gctx != nullptr);

        ggml_tensor * q      = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, sv, hv, nt, 1);
        ggml_tensor * k      = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, sv, hv, nt, 1);
        ggml_tensor * v      = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, sv, hv, nt, 1);
        ggml_tensor * g      = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, 1,  hv, nt, 1);
        ggml_tensor * beta   = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, 1,  hv, nt, 1);
        ggml_tensor * state  = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, sv, sv, hv, 1);
        ggml_tensor * parent = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_I32, nt);
        ggml_tensor * gdn    = ggml_gated_delta_net(gctx.get(), q, k, v, g, beta, state, 1, 0);
        ggml_gated_delta_net_set_tree_parent(gdn, parent);

        if (ggml_backend_dev_supports_op(gpu_dev, gdn)) {
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(gctx.get(), backend.get()));
            CHECK(buf != nullptr);
            ggml_backend_buffer_clear(buf.get(), 0);

            auto bfs40 = make_bfs40_overflow_parent();
            ggml_backend_tensor_set(parent, bfs40.data(), 0, bfs40.size() * sizeof(int32_t));

            ggml_cgraph * gf = ggml_new_graph(gctx.get());
            ggml_build_forward_expand(gf, gdn);
            const ggml_status st = ggml_backend_graph_compute(backend.get(), gf);
            CHECK(st == GGML_STATUS_FAILED);

            // Control: valid 40-col chain parent on the same graph must succeed.
            std::vector<int32_t> chain40(40, -1);
            for (int32_t c = 1; c < 40; ++c) {
                chain40[(size_t) c] = c - 1;
            }
            ggml_backend_tensor_set(parent, chain40.data(), 0, chain40.size() * sizeof(int32_t));
            const ggml_status st_ok = ggml_backend_graph_compute(backend.get(), gf);
            CHECK(st_ok == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend.get());
            printf("  gpu slot-overflow pre-launch refusal: ok\n");
        }
    }

    printf("  refusal and planning suite: ok\n");
}

// LLAMA_Q4S_TREE stage 1: synthetic qwen4exp model (3 GDN layers + 1 full-attention layer,
// 4-stream hyper-connections, PLE n-gram table + dilated PLE conv on layer 0).
static gguf_context_ptr make_qwen4exp_gguf(bool with_qsa) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab    = TEST_N_VOCAB;
    const uint32_t n_ctx      = TEST_N_CTX;
    const uint32_t n_embd     = 128;
    const uint32_t n_head     = 2;
    const uint32_t n_head_kv  = 2;
    const uint32_t n_ff       = 256;
    const uint32_t n_layer    = 4; // layers 0, 1, 2 = GDN (layer 0 + PLE); layer 3 = full attention
    const uint32_t n_head_dim = n_embd / n_head; // 64 (standard FA + GDN head dim)

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llama_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_head_dim);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_head_dim);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>{ n_head_dim / 4, n_head_dim / 4, n_head_dim / 4, n_head_dim / 4 });
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,               uint32_t(128)); // H_v = 2, S_v = 64 -> conv_dim = 384 (multiple of 128)
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,              uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,               uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,           uint32_t(2));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,              uint32_t(2));
    ms.add_kv(LLM_KV_SSM_OUTPUT_GATE_TYPE,         "sigmoid");
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));   // hc_dim = 512 (multiple of 128)
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(32));

    // PLE on layer 0 (dil = 3, kern = 4 -> hist = 9, 4 heads x 32 = 128 == n_embd)
    ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>{ 0u });
    ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
    ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
    ms.add_kv(LLM_KV_PLE_CONV_KERNEL,              uint32_t(4));
    ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,             uint32_t(0));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(32));
    ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>{ 1000003ull, 1000033ull, 1000037ull });
    ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>{ 0ull, 64ull, 128ull, 192ull });
    ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>{ 64ull, 64ull, 64ull, 64ull });

    if (with_qsa) {
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>{ 0u, 0u, 0u, 4u });
    }

    std::vector<std::string> tok_list(n_vocab);
    std::vector<float>       tok_scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_list[i] = "tok_" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   tok_list);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, tok_scores);

    return ret;
}

static llama_model_ptr make_qwen4exp_model(ggml_backend_dev_t gpu_dev, bool with_qsa) {
    gguf_context_ptr gguf = make_qwen4exp_gguf(with_qsa);
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t devs[2] = { gpu_dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = gpu_dev != nullptr ? 99 : 0;

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), fill_tensor_data, nullptr, mparams));
    CHECK(model != nullptr);

    model->cls_out              = nullptr;
    model->cls_out_b            = nullptr;
    model->output_s             = nullptr;
    model->per_layer_tok_embd_s = nullptr;
    for (auto & layer : model->layers) {
        layer.k_cache_s = nullptr;
        layer.v_cache_s = nullptr;
        layer.wq_s = layer.wk_s = layer.wv_s = layer.wo_s = nullptr;
        layer.wqkv_s = layer.wqkv_gate_s = nullptr;
        layer.ffn_gate_s = layer.ffn_down_s = layer.ffn_up_s = nullptr;
        layer.ssm_in_s = layer.ssm_out_s = layer.ssm_alpha_s = layer.ssm_beta_s = nullptr;
        layer.wq_in_s = layer.wk_in_s = layer.wv_in_s = layer.wo_in_s = nullptr;
        layer.wqkv_in_s = layer.wqkv_gate_in_s = nullptr;
        layer.ffn_gate_in_s = layer.ffn_down_in_s = layer.ffn_up_in_s = nullptr;
        layer.ssm_in_in_s = layer.ssm_out_in_s = layer.ssm_alpha_in_s = layer.ssm_beta_in_s = nullptr;
    }

    return model;
}

static void run_qwen4exp_stage1_suite(ggml_backend_dev_t gpu_dev, const char * tag) {
    printf("qwen4exp stage-1 suite (%s):\n", tag);
    const bool is_gpu = gpu_dev != nullptr;
    auto model_no_qsa = make_qwen4exp_model(gpu_dev, /*with_qsa=*/ false);

    // 1. Default OFF (LLAMA_Q4S_TREE unset/0): qwen4exp must be refused cleanly.
    {
        scoped_env e0("LLAMA_Q4S_TREE", "0");
        auto ctx = make_ctx(model_no_qsa.get(), is_gpu, 4, false);
        CHECK(llama_tree1seq_unsupported(ctx.get()) != nullptr);
    }

    // 2. QSA flag gating: LLAMA_Q4S_TREE=0 must refuse QSA; LLAMA_Q4S_TREE=1 accepts QSA (Stage 2).
    {
        auto model_qsa = make_qwen4exp_model(gpu_dev, /*with_qsa=*/ true);
        {
            scoped_env e0("LLAMA_Q4S_TREE", "0");
            auto ctx = make_ctx(model_qsa.get(), is_gpu, 4, false);
            CHECK(llama_tree1seq_unsupported(ctx.get()) != nullptr);
        }
        {
            scoped_env e1("LLAMA_Q4S_TREE", "1");
            auto ctx = make_ctx(model_qsa.get(), is_gpu, 4, false);
            CHECK(llama_tree1seq_unsupported(ctx.get()) == nullptr);
        }
    }

    // 3. LLAMA_Q4S_TREE=1: 7-col multi-leaf tree (chain of 4 + 3 leaves at depths 0 & 1) across rollback modes.
    //    parent: 0(-1) -> 1(0) -> 2(1) -> 3(2); leaf 4(parent=1, d=2), leaf 5(parent=0, d=1), leaf 6(parent=0, d=1).
    const std::vector<llama_token> prompt    = { 5, 11, 23, 37, 41, 53, 67, 71, 83, 97 }; // 10 > PLE hist=9
    const std::vector<int32_t>     parent    = { -1, 0, 1, 2, 1, 0, 0 };
    const std::vector<llama_token> tree_toks = { 13, 19, 29, 31, 47, 59, 61 };
    const std::vector<llama_token> cont_toks = { 73, 79, 89, 101 };
    const std::vector<std::vector<int32_t>> paths = {
        { 0, 1, 2, 3 }, // full chain
        { 0, 1, 4 },    // depth-1 leaf
        { 0, 5 },       // depth-0 leaf 1
        { 0, 6 },       // depth-0 leaf 2
        { 0 },          // anchor only
    };

    struct mode_cfg {
        uint32_t n_rs_seq;
        bool     gdn_replay;
        const char * name;
    };
    const mode_cfg modes[] = {
        { 0, false, "n_rs_seq=0" },
        { 4, false, "n_rs_seq=4_shift" },
        { 4, true,  "n_rs_seq=4_gdn_replay" },
    };

    const double tol_abs  = is_gpu ? 2e-3 : 5e-4;
    const double tol_nmse = is_gpu ? 1e-5 : 1e-6;

    scoped_env e1("LLAMA_Q4S_TREE", "1");
    for (const auto & mc : modes) {
        for (const auto & path : paths) {
            std::vector<llama_token> accepted_toks;
            for (int32_t c : path) {
                accepted_toks.push_back(tree_toks[(size_t) c]);
            }

            // Tree context: prompt -> 7-col tree verify -> commit path -> continuation
            auto ctx_t = make_ctx(model_no_qsa.get(), is_gpu, mc.n_rs_seq, mc.gdn_replay);
            CHECK(llama_tree1seq_unsupported(ctx_t.get()) == nullptr);
            CHECK(decode_seq_batch(ctx_t.get(), prompt, 0, false));

            std::vector<std::vector<float>> tree_logits;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, parent, (llama_pos) prompt.size(), &tree_logits));
            CHECK(llama_tree1seq_declined(ctx_t.get(), 0) == nullptr);
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), (int32_t) path.size()));

            // Reference context: prompt -> standalone chain of accepted_toks
            auto ctx_r = make_ctx(model_no_qsa.get(), is_gpu, mc.n_rs_seq, mc.gdn_replay);
            CHECK(decode_seq_batch(ctx_r.get(), prompt, 0, false));
            std::vector<std::vector<float>> ref_verify;
            CHECK(decode_seq_batch(ctx_r.get(), accepted_toks, (llama_pos) prompt.size(), true, &ref_verify));

            // Verify every column along the accepted path matched standalone chain logits
            for (size_t d = 0; d < path.size(); ++d) {
                check_f32(tree_logits[(size_t) path[d]], ref_verify[d], false, tol_abs, tol_nmse, "qwen4exp_verify");
            }

            // Verify committed PLE conv state p_l[0] across all rollback planes written by tree1seq_commit
            llama_synchronize(ctx_t.get());
            llama_synchronize(ctx_r.get());
            auto * rec_t = get_hybrid(ctx_t.get())->get_mem_recr();
            auto * rec_r = get_hybrid(ctx_r.get())->get_mem_recr();
            CHECK(rec_t->p_l[0] != nullptr && rec_r->p_l[0] != nullptr);
            const int32_t cell_t = seq0_cell(rec_t);
            const int32_t cell_r = seq0_cell(rec_r);
            const uint32_t n_planes_p = mc.n_rs_seq > 0
                ? std::min<uint32_t>((uint32_t) path.size(), mc.n_rs_seq + 1)
                : 1u;
            for (uint32_t g = 0; g < n_planes_p; ++g) {
                check_f32(read_tensor_row_f32(rec_t->p_l[0], logical_plane_row(rec_t, cell_t, g, false)),
                          read_tensor_row_f32(rec_r->p_l[0], logical_plane_row(rec_r, cell_r, g, false)),
                          false, tol_abs, tol_nmse, "qwen4exp_p_l");
            }

            // Verify post-commit continuation logits (exercises committed s_l, r_l, p_l, and KV)
            std::vector<std::vector<float>> tree_cont;
            CHECK(decode_seq_batch(ctx_t.get(), cont_toks, (llama_pos) (prompt.size() + path.size()), true, &tree_cont));
            std::vector<std::vector<float>> ref_cont;
            CHECK(decode_seq_batch(ctx_r.get(), cont_toks, (llama_pos) (prompt.size() + path.size()), true, &ref_cont));
            for (size_t k = 0; k < cont_toks.size(); ++k) {
                check_f32(tree_cont[k], ref_cont[k], false, tol_abs, tol_nmse, "qwen4exp_cont");
            }
        }
        printf("  %s (%s): ok\n", mc.name, tag);
    }
}

static llama_memory_hybrid_idx * get_hybrid_idx(llama_context * ctx) {
    auto * h = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory());
    CHECK(h != nullptr && h->get_mem_idx() != nullptr);
    return h;
}

static void check_idx_cell_parity(llama_context * ctx, uint32_t expected_used) {
    auto * h = get_hybrid_idx(ctx);
    const auto & c_attn = h->get_mem_attn()->get_cells(0);
    const auto & c_idx  = h->get_mem_idx()->get_cells(0);
    CHECK(c_attn.get_used() == expected_used);
    CHECK(c_idx.get_used()  == expected_used);
    CHECK(c_attn.seq_pos_get(0) == c_idx.seq_pos_get(0));
}

static std::vector<llama_token> make_test_tokens(size_t n, uint32_t seed_off) {
    std::vector<llama_token> toks(n);
    for (size_t i = 0; i < n; ++i) {
        toks[i] = (llama_token) (1 + ((i * 37u + seed_off * 13u + 5u) % (TEST_N_VOCAB - 2)));
    }
    return toks;
}

// LLAMA_Q4S_TREE stage 2: QSA sparse-attention + k-pool indexer tree verification & commit.
static void run_qwen4exp_stage2_qsa_suite(ggml_backend_dev_t gpu_dev, const char * tag) {
    printf("qwen4exp stage-2 QSA suite (%s):\n", tag);
    const bool is_gpu = gpu_dev != nullptr;
    auto model_qsa = make_qwen4exp_model(gpu_dev, /*with_qsa=*/ true);

    const std::vector<int32_t>     parent    = { -1, 0, 1, 2, 1, 0, 0 };
    const std::vector<llama_token> tree_toks = { 13, 19, 29, 31, 47, 59, 61 };
    const std::vector<llama_token> tree2     = { 67, 71, 73, 79, 83, 89, 97 };
    const std::vector<llama_token> cont_toks = { 101, 103, 107, 109, 113 }; // 5 > kpool=4: crosses a pool boundary
    const std::vector<std::vector<int32_t>> paths = {
        { 0, 1, 2, 3 }, // full chain
        { 0, 1, 4 },    // depth-1 leaf
        { 0, 5 },       // depth-0 leaf 1
        { 0, 6 },       // depth-0 leaf 2
        { 0 },          // anchor only
    };

    const double tol_abs  = is_gpu ? 2e-3 : 5e-4;
    const double tol_nmse = is_gpu ? 1e-5 : 1e-6;

    // 1. Flag OFF refusal
    {
        scoped_env e0("LLAMA_Q4S_TREE", "0");
        auto ctx = make_ctx(model_qsa.get(), is_gpu, 4, false);
        CHECK(llama_tree1seq_unsupported(ctx.get()) != nullptr);
        CHECK(!llama_tree1seq_set(ctx.get(), 0, parent.data(), (int32_t) parent.size()));
    }

    scoped_env e1("LLAMA_Q4S_TREE", "1");

    // 2. All 4 mod-kpool (r_pre in {0,1,2,3}) short prompts + long sparse prompts (P_pre = 8 > n_top_pool = 4)
    const size_t prompt_lens[] = { 8, 9, 10, 11, 34, 35 };
    for (size_t plen : prompt_lens) {
        const auto prompt = make_test_tokens(plen, (uint32_t) plen);
        for (const auto & path : paths) {
            std::vector<llama_token> accepted_toks;
            for (int32_t c : path) {
                accepted_toks.push_back(tree_toks[(size_t) c]);
            }

            auto ctx_t = make_ctx(model_qsa.get(), is_gpu, 4, true);
            auto ctx_r = make_ctx(model_qsa.get(), is_gpu, 4, true);
            CHECK(llama_tree1seq_unsupported(ctx_t.get()) == nullptr);
            CHECK(decode_seq_batch(ctx_t.get(), prompt, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), prompt, 0, false));

            std::vector<std::vector<float>> tree_logits;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, parent, (llama_pos) plen, &tree_logits));
            CHECK(llama_tree1seq_declined(ctx_t.get(), 0) == nullptr);
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), (int32_t) path.size()));
            check_idx_cell_parity(ctx_t.get(), (uint32_t) (plen + path.size()));

            std::vector<std::vector<float>> ref_verify;
            CHECK(decode_seq_batch(ctx_r.get(), accepted_toks, (llama_pos) plen, true, &ref_verify));
            check_idx_cell_parity(ctx_r.get(), (uint32_t) (plen + path.size()));

            char ctag[96];
            snprintf(ctag, sizeof(ctag), "qsa-%s-p%zu-n%zu", tag, plen, path.size());
            for (size_t d = 0; d < path.size(); ++d) {
                check_f32(tree_logits[(size_t) path[d]], ref_verify[d], false, tol_abs, tol_nmse, ctag);
            }

            std::vector<std::vector<float>> tree_cont, ref_cont;
            CHECK(decode_seq_batch(ctx_t.get(), cont_toks, (llama_pos) (plen + path.size()), true, &tree_cont));
            CHECK(decode_seq_batch(ctx_r.get(), cont_toks, (llama_pos) (plen + path.size()), true, &ref_cont));
            check_idx_cell_parity(ctx_t.get(), (uint32_t) (plen + path.size() + cont_toks.size()));
            for (size_t k = 0; k < cont_toks.size(); ++k) {
                check_f32(tree_cont[k], ref_cont[k], false, tol_abs, tol_nmse, ctag);
            }
        }
    }
    printf("  QSA mod-4 & sparse top-k alignments (%s): ok\n", tag);

    // 3. Mixed pre-tree + tree ubatch (t_tree0 = 2, N_pre = 34 -> P_pre = 8 > n_top_pool = 4, r_pre = 2)
    {
        const auto p32     = make_test_tokens(32, 7);
        const auto ub_pref = make_test_tokens(2,  19);
        const std::vector<std::vector<int32_t>> mpaths = { { 0, 1, 4 }, { 0, 5 } };
        for (const auto & path : mpaths) {
            std::vector<llama_token> chain_all = ub_pref;
            for (int32_t c : path) {
                chain_all.push_back(tree_toks[(size_t) c]);
            }

            auto ctx_t = make_ctx(model_qsa.get(), is_gpu, 0, false);
            auto ctx_r = make_ctx(model_qsa.get(), is_gpu, 0, false);
            CHECK(decode_seq_batch(ctx_t.get(), p32, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), p32, 0, false));

            std::vector<std::vector<float>> lg_t, lg_r;
            CHECK(decode_tree_batch(ctx_t.get(), ub_pref, tree_toks, parent, 32, &lg_t));
            CHECK(llama_tree1seq_declined(ctx_t.get(), 0) == nullptr);
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path.data(), (int32_t) path.size()));
            check_idx_cell_parity(ctx_t.get(), (uint32_t) (34 + path.size()));

            CHECK(decode_seq_batch(ctx_r.get(), chain_all, 32, true, &lg_r));
            for (size_t d = 0; d < path.size(); ++d) {
                check_f32(lg_t[(size_t) path[d]], lg_r[ub_pref.size() + d], false, tol_abs, tol_nmse, "qsa-mixed-ub");
            }

            std::vector<std::vector<float>> cont_t, cont_r;
            CHECK(decode_seq_batch(ctx_t.get(), cont_toks, (llama_pos) (34 + path.size()), true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), cont_toks, (llama_pos) (34 + path.size()), true, &cont_r));
            for (size_t k = 0; k < cont_toks.size(); ++k) {
                check_f32(cont_t[k], cont_r[k], false, tol_abs, tol_nmse, "qsa-mixed-cont");
            }
        }
        printf("  QSA mixed pre-tree + tree ubatch (%s): ok\n", tag);
    }

    // 4. Back-to-back two-round tree verify + commit + continuation (no chain decode in between)
    {
        const auto p34 = make_test_tokens(34, 11);
        const std::vector<int32_t> path1 = { 0, 1, 4 }; // commit 3 tokens -> pos 34, 35, 36
        const std::vector<int32_t> path2 = { 0, 5 };    // commit 2 tokens -> pos 37, 38
        std::vector<llama_token> acc1, acc2;
        for (int32_t c : path1) { acc1.push_back(tree_toks[(size_t) c]); }
        for (int32_t c : path2) { acc2.push_back(tree2[(size_t) c]); }

        auto ctx_t = make_ctx(model_qsa.get(), is_gpu, 4, true);
        auto ctx_r = make_ctx(model_qsa.get(), is_gpu, 4, true);
        CHECK(decode_seq_batch(ctx_t.get(), p34, 0, false));
        CHECK(decode_seq_batch(ctx_r.get(), p34, 0, false));

        // Round 1
        std::vector<std::vector<float>> lg_t1, lg_r1;
        CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, parent, 34, &lg_t1));
        CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path1.data(), (int32_t) path1.size()));
        check_idx_cell_parity(ctx_t.get(), 37);
        CHECK(decode_seq_batch(ctx_r.get(), acc1, 34, true, &lg_r1));
        for (size_t d = 0; d < path1.size(); ++d) {
            check_f32(lg_t1[(size_t) path1[d]], lg_r1[d], false, tol_abs, tol_nmse, "qsa-2round-r1");
        }

        // Round 2 (immediate second tree verify)
        std::vector<std::vector<float>> lg_t2, lg_r2;
        CHECK(decode_tree_batch(ctx_t.get(), {}, tree2, parent, 37, &lg_t2));
        CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path2.data(), (int32_t) path2.size()));
        check_idx_cell_parity(ctx_t.get(), 39);
        CHECK(decode_seq_batch(ctx_r.get(), acc2, 37, true, &lg_r2));
        for (size_t d = 0; d < path2.size(); ++d) {
            check_f32(lg_t2[(size_t) path2[d]], lg_r2[d], false, tol_abs, tol_nmse, "qsa-2round-r2");
        }

        std::vector<std::vector<float>> cont_t, cont_r;
        CHECK(decode_seq_batch(ctx_t.get(), cont_toks, 39, true, &cont_t));
        CHECK(decode_seq_batch(ctx_r.get(), cont_toks, 39, true, &cont_r));
        for (size_t k = 0; k < cont_toks.size(); ++k) {
            check_f32(cont_t[k], cont_r[k], false, tol_abs, tol_nmse, "qsa-2round-cont");
        }
        printf("  QSA back-to-back 2-round tree verify (%s): ok\n", tag);
    }

    // 5. Compact pool storage (LLAMA_QSA_POOL_COMPACT=1, with raw on device and raw on host + Q8 pool)
    {
        struct compact_cfg {
            const char * raw_host;
            const char * pool_q8;
            const char * label;
        };
        const compact_cfg cfgs[] = {
            { "0", "0", "compact-f16" },
            { "1", "1", "compact-hostraw-q8" },
        };
        const auto p34 = make_test_tokens(34, 23);
        const std::vector<int32_t> path1 = { 0, 1, 4 };
        const std::vector<int32_t> path2 = { 0, 6 };
        std::vector<llama_token> acc1, acc2;
        for (int32_t c : path1) { acc1.push_back(tree_toks[(size_t) c]); }
        for (int32_t c : path2) { acc2.push_back(tree2[(size_t) c]); }

        for (const auto & cfg : cfgs) {
            scoped_env ec("LLAMA_QSA_POOL_COMPACT", "1");
            scoped_env er("LLAMA_QSA_RAW_HOST",     cfg.raw_host);
            scoped_env eq("LLAMA_QSA_POOL_Q8",      cfg.pool_q8);

            auto ctx_t = make_ctx(model_qsa.get(), is_gpu, 4, true);
            auto ctx_r = make_ctx(model_qsa.get(), is_gpu, 4, true);
            CHECK(get_hybrid_idx(ctx_t.get())->has_compact_pool());
            CHECK(llama_tree1seq_unsupported(ctx_t.get()) == nullptr);

            CHECK(decode_seq_batch(ctx_t.get(), p34, 0, false));
            CHECK(decode_seq_batch(ctx_r.get(), p34, 0, false));

            std::vector<std::vector<float>> lg_t1, lg_r1, lg_t2, lg_r2, cont_t, cont_r;
            CHECK(decode_tree_batch(ctx_t.get(), {}, tree_toks, parent, 34, &lg_t1));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path1.data(), (int32_t) path1.size()));
            check_idx_cell_parity(ctx_t.get(), 37);
            CHECK(decode_seq_batch(ctx_r.get(), acc1, 34, true, &lg_r1));
            for (size_t d = 0; d < path1.size(); ++d) {
                check_f32(lg_t1[(size_t) path1[d]], lg_r1[d], false, tol_abs, tol_nmse, cfg.label);
            }

            CHECK(decode_tree_batch(ctx_t.get(), {}, tree2, parent, 37, &lg_t2));
            CHECK(llama_tree1seq_commit(ctx_t.get(), 0, path2.data(), (int32_t) path2.size()));
            check_idx_cell_parity(ctx_t.get(), 39);
            CHECK(decode_seq_batch(ctx_r.get(), acc2, 37, true, &lg_r2));
            for (size_t d = 0; d < path2.size(); ++d) {
                check_f32(lg_t2[(size_t) path2[d]], lg_r2[d], false, tol_abs, tol_nmse, cfg.label);
            }

            CHECK(decode_seq_batch(ctx_t.get(), cont_toks, 39, true, &cont_t));
            CHECK(decode_seq_batch(ctx_r.get(), cont_toks, 39, true, &cont_r));
            for (size_t k = 0; k < cont_toks.size(); ++k) {
                check_f32(cont_t[k], cont_r[k], false, tol_abs, tol_nmse, cfg.label);
            }
        }
        printf("  QSA compact pool + host-raw + Q8 (%s): ok\n", tag);
    }

    // 6. Plain-chain tree equivalence (parent = {-1, 0, 1, 2})
    {
        const auto p34 = make_test_tokens(34, 31);
        const std::vector<int32_t>     chain_parent = { -1, 0, 1, 2 };
        const std::vector<llama_token> chain_toks   = { 13, 19, 29, 31 };
        const std::vector<int32_t>     chain_path   = { 0, 1, 2, 3 };

        auto ctx_t = make_ctx(model_qsa.get(), is_gpu, 4, true);
        auto ctx_r = make_ctx(model_qsa.get(), is_gpu, 4, true);
        CHECK(decode_seq_batch(ctx_t.get(), p34, 0, false));
        CHECK(decode_seq_batch(ctx_r.get(), p34, 0, false));

        std::vector<std::vector<float>> lg_t, lg_r, cont_t, cont_r;
        CHECK(decode_tree_batch(ctx_t.get(), {}, chain_toks, chain_parent, 34, &lg_t));
        CHECK(llama_tree1seq_commit(ctx_t.get(), 0, chain_path.data(), 4));
        CHECK(decode_seq_batch(ctx_r.get(), chain_toks, 34, true, &lg_r));
        for (size_t d = 0; d < 4; ++d) {
            check_f32(lg_t[d], lg_r[d], false, tol_abs, tol_nmse, "qsa-plain-chain");
        }
        CHECK(decode_seq_batch(ctx_t.get(), cont_toks, 38, true, &cont_t));
        CHECK(decode_seq_batch(ctx_r.get(), cont_toks, 38, true, &cont_r));
        for (size_t k = 0; k < cont_toks.size(); ++k) {
            check_f32(cont_t[k], cont_r[k], false, tol_abs, tol_nmse, "qsa-plain-chain-cont");
        }
        printf("  QSA plain-chain equivalence (%s): ok\n", tag);
    }

    // 7. Sibling isolation negative control:
    //    Two 7-col trees with identical {0, 1, 4} tokens and completely different sibling tokens
    //    at cols {2, 3, 5, 6} (where siblings 5 & 6 each complete their own candidate QSA pools!).
    //    Cols {0, 1, 4} must have ZERO sibling leakage (bit-exact on CPU, <= 1e-5 on GPU).
    {
        const auto p34 = make_test_tokens(34, 41); // r_pre = 2 -> cols 1, 5, 6 each complete a pool
        const std::vector<llama_token> tree_a = { 13, 19, 29, 31, 47, 59,  61  };
        const std::vector<llama_token> tree_b = { 13, 19, 91, 97, 47, 103, 107 };
        const std::vector<int32_t>     path   = { 0, 1, 4 };

        auto ctx_a = make_ctx(model_qsa.get(), is_gpu, 4, true);
        auto ctx_b = make_ctx(model_qsa.get(), is_gpu, 4, true);
        CHECK(decode_seq_batch(ctx_a.get(), p34, 0, false));
        CHECK(decode_seq_batch(ctx_b.get(), p34, 0, false));

        std::vector<std::vector<float>> lg_a, lg_b;
        CHECK(decode_tree_batch(ctx_a.get(), {}, tree_a, parent, 34, &lg_a));
        CHECK(decode_tree_batch(ctx_b.get(), {}, tree_b, parent, 34, &lg_b));

        for (int32_t c : path) {
            check_f32(lg_a[(size_t) c], lg_b[(size_t) c], !is_gpu, is_gpu ? 1e-5 : 0.0, is_gpu ? 1e-10 : 0.0, "qsa-sibling-iso");
        }
        // Sanity: sibling columns themselves must measurably differ
        for (int32_t sc : { 2, 3, 5, 6 }) {
            const cmp_stats st = compare_f32(lg_a[(size_t) sc], lg_b[(size_t) sc]);
            CHECK(st.max_abs > 1e-3);
        }

        CHECK(llama_tree1seq_commit(ctx_a.get(), 0, path.data(), (int32_t) path.size()));
        CHECK(llama_tree1seq_commit(ctx_b.get(), 0, path.data(), (int32_t) path.size()));
        std::vector<std::vector<float>> cont_a, cont_b;
        CHECK(decode_seq_batch(ctx_a.get(), cont_toks, 37, true, &cont_a));
        CHECK(decode_seq_batch(ctx_b.get(), cont_toks, 37, true, &cont_b));
        for (size_t k = 0; k < cont_toks.size(); ++k) {
            check_f32(cont_a[k], cont_b[k], !is_gpu, is_gpu ? 1e-5 : 0.0, is_gpu ? 1e-10 : 0.0, "qsa-sibling-iso-cont");
        }
        printf("  QSA sibling isolation negative control (%s): ok\n", tag);
    }
}

} // namespace

int main(int argc, char ** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }

    ggml_backend_load_all();
    llama_backend_init();
    init_weight_pool(42, 0.08f);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr);
    ggml_backend_dev_t gpu_dev = cpu_only ? nullptr : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);

    {
        auto cpu_model = make_model(nullptr);
        run_cpu_bit_exact_suite(cpu_model.get());
        run_sibling_suite(cpu_model.get(), false, "cpu");
        run_full_matrix(cpu_model.get(), false, "cpu");
        run_refusal_and_planning_suite(cpu_model.get(), gpu_dev);
    }

    if (gpu_dev != nullptr) {
        auto gpu_model = make_model(gpu_dev);
        run_sibling_suite(gpu_model.get(), true, "gpu");
        run_full_matrix(gpu_model.get(), true, "gpu");
    }

    run_qwen4exp_stage1_suite(nullptr, "cpu");
    run_qwen4exp_stage2_qsa_suite(nullptr, "cpu");
    if (gpu_dev != nullptr) {
        run_qwen4exp_stage1_suite(gpu_dev, "gpu");
        run_qwen4exp_stage2_qsa_suite(gpu_dev, "gpu");
    }

    llama_backend_free();
    printf("test-spec-tree1seq-decode: all ok\n");
    return 0;
}
