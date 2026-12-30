// SJ-KVaRN sequence state save/restore (llama_state_seq_* / llama_state_* on an SJ-KVaRN cache).
//
// Generated 4-layer llama (head 256, 2 KV heads, CPU only, no model file). For every body type the cache
// ships with (4/4 scalar, 3/3 scalar, 3/3 trellis, 3/2 trellis, a tiered 3/2t + 4/4 edge, and the q8_0 / f16
// staging variants) it:
//   1. fills the cache past several sealed groups with the adaptive tail plus a partial tail group,
//   2. saves the sequence state, restores it into a fresh context, and compares the sealed records, the
//      sink rows (staging + fp16 sink) and the exact tail rows byte for byte against the source cache,
//   3. continues both caches with the same tokens through further seals, a rollback above B and the
//      adaptive-tail flush, requiring bit-identical logits and identical records afterwards,
//   4. round-trips the whole-context state and a state file,
//   5. checks that restoring into a cache with a different SJ-KVaRN config (body type, bits, tail, staging,
//      plain cache) fails and leaves the target cache untouched.
// A generated qwen2vl (M-RoPE) model checks image prompts, whose tokens share a position (run_mrope).
//
//   test-sjkvarn-state          all cases
//   test-sjkvarn-state --scalar-only [tmp_dir]   native scalar 4/4 state and multi-sequence checks
//   test-sjkvarn-state --resident [tmp_dir]   CUDA split-body state round trips
//   test-sjkvarn-state --device-bytes   CPU device-snapshot packed-byte regression
//   test-sjkvarn-state --exact-sink   CPU exact checkpoints below and across the sink boundary
//   test-sjkvarn-state --compact [tmp_dir]   CUDA compact attention on saved and truncated SJ state
//   test-sjkvarn-state --lsa-ckpt [tmp_dir], --lsa-ckpt-window [tmp_dir], --lsa-ckpt-means [tmp_dir]   CPU: sparse attention after going
//                               back to a checkpoint: plain, on a cache with sliding windows, with block means. Minutes each
//   test-sjkvarn-state --failed-restore-clear   CPU state_clear after a restore (failed hybrid restore undo)

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-sjkvarn.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-cpp.h"

#include "gguf.h"

#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-lsa.h"
#include "../src/llama-split-buft.h"
#include "../src/llama-context.h"
#include "../src/llama-io.h"
#include "../src/llama-ext.h"
#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"
#include "test-kv-writer.h"
#include "../src/llama-model.h"
#include "../src/llama-ple-prefetch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef _WIN32
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

static const uint32_t n_vocab = 128, n_embd = 512, n_layer = 4;

static std::string g_last_error;

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen(std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & v : tmp) v = dis(gen);
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_model(bool resident = false, llm_arch arch = LLM_ARCH_LLAMA, uint32_t head_dim = n_embd/2) {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(arch, meta); // the saver no longer takes (arch, ctx)
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(arch));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(8192));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             2*head_dim);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          uint32_t(768));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
        if (arch == LLM_ARCH_QWEN2VL) {
            const int32_t sections[4] = { 32, 48, 48, 0 }; // M-RoPE: time, y, x
            gguf_set_arr_data(meta, (std::string(llm_arch_name(arch)) + ".rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
        }
        if (arch == LLM_ARCH_MUSE_GLIMMER) { // one global layer in four
            ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(256));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, head_dim);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, head_dim);
            ms.add_kv(LLM_KV_LOGIT_SCALE, 1.0f);
        }
        if (arch == LLM_ARCH_GEMMA4) {
            const uint32_t pattern[n_layer] = { 1, 0, 1, 0 };
            const auto key = std::string(llm_arch_name(arch)) + ".attention.sliding_window_pattern";
            gguf_set_arr_data(meta, key.c_str(), GGUF_TYPE_UINT32, pattern, n_layer);
            ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(256));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA, uint32_t(256));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, uint32_t(256));
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, uint32_t(256));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(0));
        }
        std::vector<std::string> tokens(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) tokens[i] = "tok_" + std::to_string(i);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(n_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    if (resident || getenv("SJ_TEST_GPU")) {
        mp.n_gpu_layers = 99;
    } else {
        mp.devices = no_devices; // CPU only, also in a CUDA build
    }
    llama_model * model = llama_model_init_from_user(meta, tensor_data, nullptr, mp);
    gguf_free(meta);
    if (model) { // the maker of tensors also gives the optional biases on K: rows of 6-bit values are refused with them
        for (auto & l : model->layers) { l.wk_b = l.bk = nullptr; }
    }
    if (model && resident) {
        // The cache reads QSA eligibility from these per-layer values; the LLAMA graph ignores them.
        model->hparams.dsv4_compress_ratios.fill(0);
        model->hparams.dsv4_compress_ratios[0] = 16;
        model->hparams.dsv4_compress_ratios[2] = 16;
    }
    return model;
}

struct sj_cfg {
    const char * name;
    uint32_t  bits_k, bits_v;
    ggml_type body;                 // F32 scalar, I16 trellis
    ggml_type staging = GGML_TYPE_TQ6_0;
    ggml_type sink    = GGML_TYPE_F16; // F16 = separate fp16 sink, COUNT = inherit staging
    uint32_t  tail = 256, tail_max = 512, flush_chunk = 0;
    uint32_t  edge_layers = 0, edge_bits_k = 4, edge_bits_v = 4;
    ggml_type edge_body = GGML_TYPE_F32;
    bool      plain = false;        // plain f16 cache (no SJ-KVaRN)
    const char * transform = nullptr; // EXPERIMENTAL WUSH-KV transform file (--sjkvarn-transform)
    uint32_t resident = 0;
    uint32_t sink_rows = 128;
};

static llama_context * make_ctx(llama_model * model, const sj_cfg & c, uint32_t n_seq = 1, bool unified = false, uint32_t n_ctx = 4096) {
    llama_context_params cp = llama_context_default_params();
    // Several sequences each get the same position budget as a single-sequence context.
    cp.n_ctx = unified ? n_ctx : n_ctx*n_seq;
    cp.kv_unified = unified;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.n_seq_max = n_seq;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (model->arch == LLM_ARCH_GEMMA4 || model->arch == LLM_ARCH_MUSE_GLIMMER) { cp.swa_full = false; }
    if (!c.plain) {
        cp.sj_kvarn_bits_k = c.bits_k;
        cp.sj_kvarn_bits_v = c.bits_v;
        cp.sj_kvarn_body_type = c.body;
        cp.sj_kvarn_staging_type = c.staging;
        cp.sj_kvarn_sink_type = c.sink;
        cp.sj_kvarn_sink = c.sink_rows;
        cp.sj_kvarn_tail = c.tail;
        cp.sj_kvarn_tail_max = c.tail_max;
        cp.sj_kvarn_flush_chunk = c.flush_chunk;
        cp.sj_kvarn_edge_layers = c.edge_layers;
        cp.sj_kvarn_edge_bits_k = c.edge_bits_k;
        cp.sj_kvarn_edge_bits_v = c.edge_bits_v;
        cp.sj_kvarn_edge_body_type = c.edge_body;
        cp.sj_kvarn_transform = c.transform;
        cp.kv_gpu_tokens = c.resident;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx && model->arch == LLM_ARCH_GEMMA4 && getenv("SJ_TEST_GPU")) {
        try {
            auto * memory = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx));
            require(memory != nullptr, "GPU mixed test uses ISWA cache");
            for (uint32_t il = 0; il < n_layer; ++il) {
                auto * cache = model->hparams.is_swa(il) ? memory->get_swa() : memory->get_base();
                const ggml_tensor * body = cache->get_sj_kvarn_body(il);
                require(ggml_backend_dev_type(model->dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU, "mixed model layer runs on GPU");
                require(body && body->buffer, "mixed GPU body allocated");
                require(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(body->buffer)) == model->dev_layer(il), "mixed cache body stays on layer GPU");
            }
        } catch (...) {
            llama_free(ctx);
            throw;
        }
    }
    if (ctx && c.resident && !c.plain) {
        try {
            auto * cache = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx));
            require(cache != nullptr, "resident test uses llama_kv_cache");
            uint32_t n_split = 0, n_full = 0;
            ggml_backend_buffer_type_t split_buft = nullptr;
            size_t split_body_bytes = 0;
            for (uint32_t il = 0; il < n_layer; ++il) {
                require(model->hparams.n_embd_head_k(il) == 256, "resident test has 256-channel heads");
                const ggml_tensor * body = cache->get_sj_kvarn_body(il);
                require(body && body->buffer, "resident body allocated");
                const auto buft = ggml_backend_buffer_get_type(body->buffer);
                // llama_buft_is_qsa_split: the CLOCK pool (GGML_CUDA_QSA_RESIDENT_CLOCK, default on) or the Resident body
                const char * name = ggml_backend_buft_name(buft);
                const bool split = llama_buft_is_qsa_split(buft);
                require(split == (model->hparams.dsv4_compress_ratios[il] > 0), "only eligible QSA layers use split bodies (layer " +
                        std::to_string(il) + ": " + name + ")");
                require(ggml_backend_buft_get_device(buft) == model->dev_layer(il), "body stays on the model layer device");
                require(ggml_backend_dev_type(model->dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU, "resident state test runs on GPU");
                if (split) {
                    split_buft = buft;
                    split_body_bytes += ggml_nbytes(body);
                    ++n_split;
                } else {
                    ++n_full;
                }
            }
            require(n_split == 2 && n_full == 2, "resident state test has two split and two full bodies");
            const auto breakdown = static_cast<const llama_memory_i *>(cache)->memory_breakdown();
            require(breakdown.find(split_buft) == breakdown.end(), "split QSA body is split in memory breakdown");
            const auto host_it = breakdown.find(ggml_backend_cpu_buffer_type());
            require(host_it != breakdown.end() && host_it->second >= split_body_bytes,
                    "split QSA host master is counted in memory breakdown");
        } catch (...) {
            llama_free(ctx);
            throw;
        }
    }
    return ctx;
}

static llama_token token_at(llama_pos p, int salt) { return (llama_token) ((p*37 + salt*11 + 5) % n_vocab); }

// decode [from, to) in chunks of `width`; returns the logits of the last position
static std::vector<float> decode(llama_context * ctx, llama_pos from, llama_pos to, int width, int salt = 0, llama_seq_id seq = 0) {
    std::vector<float> last;
    for (llama_pos p = from; p < to;) {
        const int n = std::min<int>(width, to - p);
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = token_at(p + j, salt);
            batch.pos[j] = p + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = seq;
            batch.logits[j] = j + 1 == n;
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "decode");
        p += n;
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "logits present");
        last.assign(logits, logits + n_vocab);
    }
    return last;
}

static llama_kv_cache * cache_of(llama_context * ctx) {
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx));
    require(kv != nullptr, "llama_kv_cache memory");
    return kv;
}

static std::vector<int32_t> descriptor(llama_kv_cache * cache, llama_pos next_pos) {
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    llama_ubatch ubatch = {};
    ubatch.pos = &next_pos;
    ubatch.n_seqs_unq = 1;
    ggml_tensor * desc = cache->build_input_sj_kvarn_desc(ctx, ubatch);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    require(buffer != nullptr, "allocate descriptor");
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = sinfo.s1 = 0;
    sinfo.strm  = { 0 };
    // QPOS0 is the cell of the first query row (#39). These probes ask about a position, not a placed ubatch: pass the
    // position, as QPOS0 was before #39 (only the CLOCK resident path reads it)
    sinfo.idxs  = { { (uint32_t) next_pos } };
    cache->set_input_sj_kvarn_desc(desc, &ubatch, sinfo);
    std::vector<int32_t> result(GGML_SJKVARN_DESC_N_ENTRIES);
    ggml_backend_tensor_get(desc, result.data(), 0, result.size()*sizeof(int32_t));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

static std::vector<uint8_t> tget(const ggml_tensor * t, size_t off, size_t size) {
    std::vector<uint8_t> v(size);
    if (size > 0) {
        ggml_backend_tensor_get(t, v.data(), off, size);
    }
    return v;
}

// The live contents of an SJ-KVaRN cache read straight from its tensors (independent of the state format):
// sealed records [0, (B-S)/G) per layer, sink rows [0, min(S,N)) (staging + fp16 sink), tail rows [B, N).
struct live_cache {
    uint32_t B = 0, N = 0;
    std::vector<std::vector<uint8_t>> sink_k, sink_v, f16_k, f16_v, tail_k, tail_v;
};

static live_cache snapshot(llama_context * ctx) {
    llama_kv_cache * kv = cache_of(ctx);
    const auto d = descriptor(kv, 0);
    const uint32_t S = d[GGML_SJKVARN_DESC_S], cap = d[GGML_SJKVARN_DESC_CAP];
    live_cache lc;
    lc.B = kv->get_sj_kvarn_sealed_end();
    lc.N = (uint32_t) (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1);
    const bool f16_sink = d[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;
    ggml_init_params ip = { 16*ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    llama_kv_cache::slot_info si;
    si.s0 = si.s1 = 0;
    si.strm = { 0 };
    si.idxs = { { 0 } };
    for (uint32_t il = 0; il < n_layer; ++il) {
        const ggml_tensor * k = kv->get_k(gctx, il, 0, si)->view_src;
        const ggml_tensor * v = kv->get_v(gctx, il, 0, si)->view_src;
        const uint32_t n_sink = std::min(S, lc.N);
        lc.sink_k.push_back(tget(k, 0, n_sink*k->nb[1]));
        lc.sink_v.push_back(tget(v, 0, n_sink*v->nb[1]));
        lc.f16_k.push_back(f16_sink ? tget(k, (S + cap)*k->nb[1], (size_t) n_sink*k->ne[0]*2) : std::vector<uint8_t>());
        lc.f16_v.push_back(f16_sink ? tget(v, (S + cap)*v->nb[1], (size_t) n_sink*v->ne[0]*2) : std::vector<uint8_t>());
        std::vector<uint8_t> tk, tv;
        for (uint32_t p = std::max(lc.B, S); p < lc.N; ++p) {
            const uint32_t row = S + (p - S) % cap;
            auto rk = tget(k, row*k->nb[1], k->nb[1]);
            auto rv = tget(v, row*v->nb[1], v->nb[1]);
            tk.insert(tk.end(), rk.begin(), rk.end());
            tv.insert(tv.end(), rv.begin(), rv.end());
        }
        lc.tail_k.push_back(tk);
        lc.tail_v.push_back(tv);
    }
    ggml_free(gctx);
    return lc;
}

// sealed records: the first n_rec*hkv records of each layer's pool; record size from the pool size
static std::vector<std::vector<uint8_t>> records(llama_context * ctx, uint32_t n_groups_pool) {
    llama_kv_cache * kv = cache_of(ctx);
    const auto d = descriptor(kv, 0);
    const uint32_t S = d[GGML_SJKVARN_DESC_S], G = d[GGML_SJKVARN_DESC_G];
    const uint32_t n_rec = (kv->get_sj_kvarn_sealed_end() - S)/G;
    std::vector<std::vector<uint8_t>> res;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const ggml_tensor * body = kv->get_sj_kvarn_body(il);
        const size_t per_group = ggml_nbytes(body) / n_groups_pool; // rec_bytes*hkv
        res.push_back(tget(body, 0, (size_t) n_rec*per_group));
    }
    return res;
}

static std::vector<uint8_t> seq_state(llama_context * ctx, llama_state_seq_flags flags = 0, llama_seq_id seq = 0) {
    const size_t n = llama_state_seq_get_size_ext(ctx, seq, flags);
    require(n > 0, "llama_state_seq_get_size > 0");
    std::vector<uint8_t> buf(n);
    require(llama_state_seq_get_data_ext(ctx, buf.data(), n, seq, flags) == n, "llama_state_seq_get_data");
    return buf;
}

static void device_bytes_case(llama_model * model) {
    const sj_cfg cfg = { "4/4 device bytes", 4, 4, GGML_TYPE_F32 };
    llama_context * ctx = make_ctx(model, cfg);
    require(ctx != nullptr, "device-byte context");
    try {
        decode(ctx, 0, 129, 128);
        const auto host = seq_state(ctx);
        for (int reuse = 0; reuse < 2; ++reuse) {
            const auto device = seq_state(ctx, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            decode(ctx, 129, 146, 17, 9);
            require(llama_state_seq_set_data_ext(ctx, device.data(), device.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == device.size(), "restore packed-byte snapshot");
            require(seq_state(ctx) == host, "packed-byte snapshot matches host state");
            llama_memory_clear(llama_get_memory(ctx), true);
            require(llama_state_seq_set_data_ext(ctx, device.data(), device.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == device.size(), "restore packed-byte snapshot after clear");
            require(seq_state(ctx) == host, "packed-byte snapshot survives clear");
        }
    } catch (...) {
        llama_free(ctx);
        throw;
    }
    llama_free(ctx);
}

static bool same_logits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

static void mixed_swa_slots_case(llama_model * model, sj_cfg cfg) {
    for (uint32_t sink : { 64u, 128u, 512u }) {
        cfg.sink_rows = sink;
        llama_context_ptr ctx(make_ctx(model, cfg));
        require(ctx != nullptr, "mixed SWA slot context");
        auto * memory = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx.get()));
        require(memory && memory->get_swa()->get_size() == 512, "mixed SWA slot budget");
        auto * cache = memory->get_swa();
        const auto d = descriptor(cache, 0);
        require(d[GGML_SJKVARN_DESC_CAP] > 0, "mixed SWA nonzero ring even when sink covers all slots");
        for (uint32_t p = 0; p < cache->get_size(); ++p) {
            const uint32_t row = p < sink ? p : sink + (p - sink) % d[GGML_SJKVARN_DESC_CAP];
            require(row == p, "mixed SWA slot mapping stays the identity");
        }
        ggml_context * gctx = ggml_init({ 16*ggml_tensor_overhead(), nullptr, true });
        require(gctx != nullptr, "mixed SWA slot view context");
        llama_kv_cache::slot_info si;
        si.s0 = si.s1 = 0; si.strm = { 0 }; si.idxs = { { 0 } };
        const int64_t k_rows = cache->get_k(gctx, 0, 0, si)->ne[2];
        const int64_t v_rows = cache->get_v(gctx, 0, 0, si)->ne[2];
        ggml_free(gctx);
        const int64_t expected_rows = sink == 64 ? 576 : sink == 128 ? 512 : 640;
        require(k_rows == expected_rows && v_rows == expected_rows, "mixed SWA staging has no unused whole sink padding");
        decode(ctx.get(), 0, 768, 128);
        const auto saved = seq_state(ctx.get());
        const auto logits = decode(ctx.get(), 768, 769, 1, 7);
        for (float v : logits) { require(std::isfinite(v), "mixed SWA slot logits finite"); }
        require(llama_state_seq_set_data(ctx.get(), saved.data(), saved.size(), 0) == saved.size(), "mixed SWA slot restore");
        require(seq_state(ctx.get()) == saved, "mixed SWA slot bytes survive restore");
        require(same_logits(logits, decode(ctx.get(), 768, 769, 1, 7)), "mixed SWA slot continuation unchanged");
    }
    printf("OK: mixed SWA sink sizes 64/128/512 keep bounded staging, identity slot mapping and restored bytes/logits\n");
}

static void mixed_swa_empty_case(llama_model * model, const sj_cfg & cfg) {
    llama_context_ptr src(make_ctx(model, cfg, 2));
    llama_context_ptr dst(make_ctx(model, cfg, 2));
    require(src && dst, "mixed empty-state contexts");
    const auto empty = seq_state(src.get());
    const auto expected = decode(src.get(), 0, 384, 128);
    const auto saved = seq_state(src.get());
    decode(src.get(), 0, 384, 128, 3, 1);
    decode(dst.get(), 0, 768, 128, 9);
    decode(dst.get(), 0, 384, 128, 3, 1);
    llama_pos other_pos = 384;
    auto check_other = [&]() {
        require(seq_state(dst.get(), 0, 1) == seq_state(src.get(), 0, 1), "empty restore preserves other sequence bytes");
        require(same_logits(decode(dst.get(), other_pos, other_pos + 1, 1, 3, 1),
                            decode(src.get(), other_pos, other_pos + 1, 1, 3, 1)), "empty restore preserves other sequence continuation");
        ++other_pos;
    };
    for (int reuse = 0; reuse < 2; ++reuse) {
        require(llama_state_seq_set_data(dst.get(), empty.data(), empty.size(), 0) == empty.size(), "mixed empty sequence restore");
        auto * memory = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(dst.get()));
        require(memory && memory->get_base()->seq_pos_max(0) == -1 && memory->get_swa()->seq_pos_max(0) == -1,
                "empty restore removes full and sliding cache cells");
        require(memory->get_base()->seq_pos_max(1) == other_pos - 1 && memory->get_swa()->seq_pos_max(1) == other_pos - 1,
                "empty restore preserves the other sequence");
        check_other();
        require(seq_state(dst.get()) == empty, "empty restore preserves serialized bytes");
        require(same_logits(decode(dst.get(), 0, 384, 128), expected), "empty restore matches fresh prefill logits");
        require(seq_state(dst.get()) == saved, "empty restore matches fresh prefill bytes");
        decode(dst.get(), 384, 768, 128, 9);
        require(llama_state_seq_set_data(dst.get(), saved.data(), saved.size(), 0) == saved.size(), "mixed nonempty sequence restore");
        require(seq_state(dst.get()) == saved, "other empty streams do not clear the restored sequence");
        check_other();
    }
    printf("OK: mixed empty sequence restores clear both caches and match fresh bytes/logits; nonempty multi-stream restores survive\n");
}

struct vec_io_write : llama_io_write_i {
    std::vector<uint8_t> out;
    void write(const void * src, size_t size) override { const uint8_t * p = (const uint8_t *) src; out.insert(out.end(), p, p + size); }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = out.size();
        out.resize(at + size);
        ggml_backend_tensor_get(tensor, out.data() + at, offset, size);
    }
    size_t n_bytes() override { return out.size(); }
};

// SJ-KVaRN on the global layers alone, a plain window beside it (LLAMA_SJKV_GLIM_GLOBAL_ONLY=1): server checkpoints are
// loaded without the exact flag. An exact one continues up to rounding (a restored window lies in other cells, so its sums run
// in another order), a grid one computes like a fresh prompt, and one in
// the order before the fix (global half first) is refused and leaves a cache that can be used
static void window_ckpt_case(llama_model * model, const sj_cfg & cfg) {
    auto off = [](const std::vector<float> & a, const std::vector<float> & b) {
        double d = 0.0, n = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { d += (double) (a[i] - b[i])*(a[i] - b[i]); n += (double) a[i]*a[i]; }
        return std::sqrt(d/n);
    };
    constexpr llama_state_seq_flags part = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, exact = part | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
    llama_context_ptr ctx(make_ctx(model, cfg)), ref(make_ctx(model, cfg));
    require(ctx && ref, "contexts");
    auto * mem = llama_get_memory(ctx.get());
    auto * kv = dynamic_cast<llama_kv_cache_iswa *>(mem);
    require(kv && kv->get_base()->is_sj_kvarn() && !kv->get_swa()->is_sj_kvarn(), "SJ-KVaRN on the global half alone");
    auto load = [&](const std::vector<uint8_t> & b) { return llama_state_seq_set_data_ext(ctx.get(), b.data(), b.size(), 0, part) == b.size(); };
    auto halves = [&](llama_state_seq_flags flags, size_t & n_base) { // the two halves as one state, global half first
        vec_io_write base, swa;
        kv->get_base()->state_write(base, 0, flags);
        kv->get_swa()->state_write(swa, 0, flags);
        n_base = base.out.size();
        base.out.insert(base.out.end(), swa.out.begin(), swa.out.end());
        return base.out;
    };
    for (const llama_pos n : { 1700, 1792 }) {
        const bool grid = n % 128 == 0; // on a group boundary
        llama_memory_clear(mem, true);
        decode(ctx.get(), 0, n, 128);
        const auto saved = seq_state(ctx.get(), exact), plain = seq_state(ctx.get(), part), kept = seq_state(ctx.get(), exact | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT);
        size_t n_base = 0, n_full = 0;
        const auto old_exact = halves(exact, n_base), old_plain = halves(part, n_full);
        const std::vector<uint8_t> head(saved.begin(), saved.begin() + 2*sizeof(uint32_t)); // of llama_state_seq_get_data_ext: tag, sequence
        auto with_head = [&](const uint8_t * a, const uint8_t * b) { auto v = head; v.insert(v.end(), a, b); return v; };
        auto turned = with_head(old_exact.data() + n_base, old_exact.data() + old_exact.size()); // the window first, the exact section last
        turned.insert(turned.end(), old_exact.begin(), old_exact.begin() + n_base);
        require(saved == turned, "exact checkpoint: the window, then the exact section");
        require(plain == with_head(old_plain.data() + n_full, old_plain.data() + old_plain.size()), "grid checkpoint: the window alone");
        require(llama_sj_kvarn_ckpt_sealed_end(saved.data(), saved.size(), nullptr) >= 0, "exact checkpoint: seal trailer last");

        for (const llama_pos back : { 2, 4, 40 }) { // [CKPTBACK] saved that many tokens later: the same bytes
            require(llama_state_seq_back_max(ctx.get(), -1) >= back, "a window cache can save an older state");
            decode(ctx.get(), n, n + back, 128, 3);
            require(llama_state_seq_back_max(ctx.get(), 0) >= back, "the older window is still there");
            for (const auto * b : { &saved, &plain }) {
                auto late = seq_state(ctx.get(), (b == &saved ? exact : part) | LLAMA_STATE_SEQ_FLAGS_BACK(back));
                require(late.size() == b->size(), "state of " + std::to_string(back) + " tokens ago: size");
                if (b == &saved) { // the sealed end before the last call (word 4 of the exact section) is the one of the later call
                    std::copy_n(b->begin() + plain.size() + 4*sizeof(uint32_t), sizeof(uint32_t), late.begin() + plain.size() + 4*sizeof(uint32_t));
                }
                const size_t at = std::mismatch(late.begin(), late.end(), b->begin()).first - late.begin();
                require(at == late.size(), "state of " + std::to_string(back) + " tokens ago: byte " + std::to_string(at) + " of " + std::to_string(late.size()) +
                        (b == &saved ? ", exact" : ", grid"));
            }
            require(llama_memory_seq_rm(mem, 0, n, -1), "cut back");
        }

        const auto go_on = decode(ctx.get(), n, n + 300, 128, 3);
        decode(ctx.get(), n + 300, n + 1100, 128, 4); // past the window and over the ring
        require(load(saved), "exact checkpoint loaded without the exact flag: " + g_last_error);
        require(llama_memory_seq_rm(mem, 0, n, -1) && llama_memory_seq_pos_max(mem, 0) == n - 1, "exact checkpoint: cut to its end");
        const double e_exact = off(go_on, decode(ctx.get(), n, n + 300, 128, 3));
        // the same checkpoint with every window cell put back at its own place: the same sums in the same order
        decode(ctx.get(), n + 300, n + 1100, 128, 4);
        require(llama_state_seq_set_data_ext(ctx.get(), kept.data(), kept.size(), 0, part | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == kept.size() &&
                llama_memory_seq_rm(mem, 0, n, -1), "exact checkpoint with its cell layout loaded: " + g_last_error);
        const double e_kept = off(go_on, decode(ctx.get(), n, n + 300, 128, 3));
        double e_grid = 0.0;
        // scale: the same continuation behind a prompt with one other token 40 back
        llama_memory_clear(llama_get_memory(ref.get()), true);
        decode(ref.get(), 0, n - 40, 128);
        decode(ref.get(), n - 40, n - 39, 128, 9);
        decode(ref.get(), n - 39, n, 128);
        const double e_token = off(go_on, decode(ref.get(), n, n + 300, 128, 3));
        const std::string offs = std::to_string(1e6*e_exact) + "e-6, cells at their places " + std::to_string(1e6*e_kept) + "e-6, one other token " + std::to_string(1e6*e_token) + "e-6";
        require(e_kept < 1e-6, "exact checkpoint with its cell layout continues as before: " + offs);
        // the server's form packs the cells, so the same cells add up in another order. The CPU adds in F32; attention on a card adds in F16 in places, and there the
        // order alone is worth 0.00007 (RTX 3090 Ti, old and new kernels): the line above shows that nothing else differs
        require(getenv("SJ_TEST_GPU") ? e_exact < 5e-4 : e_exact < 1e-6 && e_exact < 0.05*e_token, "exact checkpoint continues up to rounding: " + offs);
        if (grid) {
            decode(ctx.get(), n + 300, n + 500, 128, 4);
            require(load(plain), "grid checkpoint loaded: " + g_last_error);
            require(llama_memory_seq_rm(mem, 0, n, -1) && llama_memory_seq_pos_max(mem, 0) == n - 1, "grid checkpoint: cut to its end");
            llama_memory_clear(llama_get_memory(ref.get()), true);
            decode(ref.get(), 0, n, 128);
            e_grid = off(decode(ref.get(), n, n + 300, 128, 5), decode(ctx.get(), n, n + 300, 128, 5));
            require(e_grid < 1e-6, "grid checkpoint computes like a fresh prompt: " + std::to_string(1e6*e_grid) + "e-6");
        }
        for (const auto * b : { &old_exact, &old_plain }) {
            g_last_error.clear();
            require(!load(with_head(b->data(), b->data() + b->size())), "a checkpoint in the old order is refused");
            require(g_last_error.find("failed to restore kv cache") != std::string::npos, "refused by the window half: " + g_last_error);
            require(llama_memory_seq_rm(mem, 0, -1, -1), "clear after the refusal");
            llama_memory_clear(llama_get_memory(ref.get()), true);
            require(off(decode(ref.get(), 0, 400, 128, 6), decode(ctx.get(), 0, 400, 128, 6)) < 1e-6, "fresh prompt after the refusal");
        }
        printf("window checkpoint at %d: exact %zu bytes off by %.1e, cells at their places %.1e, one other token %.1e%s; old order refused\n", n, saved.size(), e_exact, e_kept, e_token,
                grid ? (", grid " + std::to_string(plain.size()) + " bytes off by " + std::to_string(e_grid)).c_str() : "");
    }
    printf("OK: checkpoints with SJ-KVaRN on the global layers alone\n");
}

// Mixed D256 SWA / D512 full-history graph, with real stores, seals and slot reuse.
static void mixed_swa_case(llama_model * model, const sj_cfg & cfg, const char * tmp_dir) {
    require(model->hparams.n_rot(0) == 256 && model->hparams.n_rot(1) == 512, "mixed per-layer rotary dimensions");
    llama_context_ptr src(make_ctx(model, cfg));
    llama_context_ptr dst(make_ctx(model, cfg));
    require(src && dst, "mixed SWA contexts");
    auto * memory = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(src.get()));
    require(memory && memory->get_base()->is_sj_kvarn() && memory->get_swa()->is_sj_kvarn(), "both caches use SJ");
    require(memory->get_swa()->get_size() == 512, "SWA storage bounded to window plus ubatch");
    require(model->hparams.n_embd_head_k(0) == 256 && model->hparams.n_embd_head_k(1) == 512, "mixed head sizes");
    if (getenv("SJ_TEST_GPU")) { printf("OK: mixed CUDA placement: all 4 model layers and both SJ cache bodies on GPU\n"); }
    for (llama_pos end : { 384, 768, 1152 }) {
        decode(src.get(), end - 384, end, 128);
        const auto saved = seq_state(src.get());
        require(llama_state_seq_set_data(dst.get(), saved.data(), saved.size(), 0) == saved.size(), "mixed sequence restore");
        require(seq_state(dst.get()) == saved, "mixed sequence bytes survive wrapped slots");
        const auto a = decode(src.get(), end, end + 1, 1, 7);
        const auto b = decode(dst.get(), end, end + 1, 1, 7);
        for (float v : a) { require(std::isfinite(v), "mixed logits finite"); }
        require(same_logits(a, b), "mixed restored continuation bit-identical");
        require(llama_memory_seq_rm(llama_get_memory(src.get()), 0, end, -1), "mixed one-token rollback");
    }
    const auto before = seq_state(src.get());
    const auto partial = seq_state(src.get(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    uint32_t header[4];
    require(partial.size() >= sizeof(header) + sizeof(uint32_t), "mixed partial state header present");
    std::memcpy(header, partial.data(), sizeof(header));
    require(header[2] == 0x57534a53u, "mixed partial state starts with SWA header");
    require(header[3] <= (partial.size() - sizeof(header) - sizeof(uint32_t))/sizeof(int64_t), "mixed SWA config fits state");
    const size_t count_offset = sizeof(header) + (size_t) header[3]*sizeof(int64_t) + sizeof(uint32_t);
    require(count_offset + sizeof(uint32_t) <= partial.size(), "mixed SWA cell count present");
    for (uint32_t count : { memory->get_swa()->get_size() + 1, UINT32_MAX }) {
        auto invalid = partial;
        std::memcpy(invalid.data() + count_offset, &count, sizeof(count));
        require(llama_state_seq_set_data_ext(src.get(), invalid.data(), invalid.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0, "mixed oversized SWA cell count refused before layout allocation");
        require(seq_state(src.get()) == before, "invalid SWA cell count leaves both caches unchanged");
    }
    uint32_t cell_count;
    std::memcpy(&cell_count, partial.data() + count_offset, sizeof(cell_count));
    require(cell_count >= 2 && count_offset + (2 + (size_t) cell_count)*sizeof(uint32_t) <= partial.size(), "mixed SWA saved layout present");
    // [CKPTWIN] a context checkpoint holds the window, not the masked cells behind it; the kept cells go back to their places, so the
    // continuation has the same bits, one token at a time and in a batch that wraps around the ring. [CHATWIN] the same for a full
    // state saved with LLAMA_STATE_SEQ_FLAGS_WINDOW, put into a context that held nothing of the sequence
    if (getenv("LLAMA_CKPT_SJ_WINDOW") == nullptr) {
        require(memory->get_swa()->seq_pos_min(0) < 1152 - (llama_pos) model->hparams.n_swa, "mixed ring holds cells behind the window");
        require(cell_count == model->hparams.n_swa, "mixed checkpoint holds one window");
        const auto chat = seq_state(src.get(), LLAMA_STATE_SEQ_FLAGS_WINDOW);
        const size_t masked = memory->get_swa()->get_size() - model->hparams.n_swa; // the ring is full
        require(chat.size() + masked*sizeof(uint32_t) < before.size(), "mixed window state leaves out the cells behind the window");
        std::vector<float> logits[3][3];
        for (int window : { 0, 1, 2 }) {
            if (window == 2) {
                require(llama_memory_seq_rm(llama_get_memory(dst.get()), 0, -1, -1), "mixed clear before the window state");
            }
            const auto & full = window == 2 ? chat : before;
            require(llama_state_seq_set_data(dst.get(), full.data(), full.size(), 0) == full.size(), "mixed restore before the checkpoint");
            require(window != 1 || llama_state_seq_set_data_ext(dst.get(), partial.data(), partial.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == partial.size(), "mixed checkpoint restore");
            logits[window][0] = decode(dst.get(), 1152, 1153, 1, 9);
            require(llama_memory_seq_rm(llama_get_memory(dst.get()), 0, 1152, -1), "mixed rollback to the checkpoint");
            logits[window][1] = decode(dst.get(), 1152, 1280, 128, 11);
            logits[window][2] = decode(dst.get(), 1280, 1536, 128, 13);
        }
        for (int i = 0; i < 3; ++i) {
            require(same_logits(logits[0][i], logits[1][i]), "mixed continuation from the window alone");
            require(same_logits(logits[0][i], logits[2][i]), "mixed continuation from a full state with the window alone");
        }
        printf("OK: mixed checkpoint holds the %u cells of the window and continues with the same bits\n", cell_count);
    }
    for (int field : { 0, 1, 2 }) {
        auto invalid = partial;
        uint32_t value = memory->get_swa()->get_size() + (field == 0 ? 1 : 0);
        if (field == 2) {
            std::memcpy(&value, partial.data() + count_offset + 2*sizeof(uint32_t), sizeof(value));
        }
        std::memcpy(invalid.data() + count_offset + (1 + field)*sizeof(uint32_t), &value, sizeof(value));
        require(llama_state_seq_set_data_ext(src.get(), invalid.data(), invalid.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0, "mixed invalid SWA saved layout refused");
        require(seq_state(src.get()) == before, "invalid SWA saved layout leaves both caches unchanged");
    }
    auto duplicate = partial;
    const uint32_t streams = 2;
    std::memcpy(duplicate.data() + count_offset - sizeof(uint32_t), &streams, sizeof(streams));
    duplicate.insert(duplicate.end(), partial.begin() + count_offset, partial.end());
    g_last_error.clear();
    require(llama_state_seq_set_data_ext(dst.get(), duplicate.data(), duplicate.size(), 0,
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0, "mixed SWA per-sequence restore refuses multiple populated streams");
    require(g_last_error.find("multiple populated streams") != std::string::npos, "mixed duplicate streams rejected by stream validation");
    require(llama_state_seq_set_data(dst.get(), before.data(), before.size(), 0) == before.size(),
            "mixed sequence restores after a rejected multi-stream state");
    require(seq_state(dst.get()) == before, "mixed sequence bytes recover after a rejected multi-stream state");
    printf("OK: mixed per-sequence SWA restore rejects duplicate populated streams and recovers bytes\n");
    for (llama_seq_id id : { -2, -1, (llama_seq_id) memory->get_base()->get_n_stream() }) {
        require(!llama_sj_kvarn_prefill_cut(src.get(), id, 1024), "mixed prefill cut refuses invalid sequence IDs");
        require(seq_state(src.get()) == before, "invalid sequence cut leaves both caches unchanged");
    }
    for (llama_seq_id id : { -2, (llama_seq_id) memory->get_base()->get_n_stream(), INT32_MAX }) {
        for (llama_pos pos : { 256, 1024 }) {
            require(llama_sj_kvarn_rm_floor(src.get(), id, pos) == memory->get_base()->sj_kvarn_rm_floor(id, pos),
                    "mixed floor preserves full-cache behavior for invalid sequence IDs");
            require(seq_state(src.get()) == before, "invalid sequence floor leaves both caches unchanged");
        }
    }
    require(llama_sj_kvarn_rm_floor(src.get(), -1, 256) == 0 && llama_sj_kvarn_rm_floor(src.get(), -1, 1024) == 1024,
            "all-sequence floor still checks the retained SWA window");
    require(memory->get_base()->sj_kvarn_rm_floor(0, 256) == 256, "full cache alone allows the overwritten SWA cut");
    require(llama_sj_kvarn_rm_floor(src.get(), 0, 256) == 0, "overwritten SWA cut requires a fresh prompt");
    require(llama_sj_kvarn_rm_floor(src.get(), 0, 1024) == 1024, "recent SWA cut keeps the cached prompt");
    require(!llama_sj_kvarn_prefill_cut(src.get(), 0, 256), "prefill cut refuses an overwritten SWA window");
    require(seq_state(src.get()) == before, "refused prefill cut leaves both caches unchanged");
    require(!llama_memory_seq_rm(llama_get_memory(src.get()), 0, 128, -1), "overwritten SWA window refuses suffix cut");
    require(seq_state(src.get()) == before, "refused cut leaves both caches unchanged");
    std::vector<uint8_t> whole(llama_state_get_size(src.get()));
    require(llama_state_get_data(src.get(), whole.data(), whole.size()) == whole.size(), "mixed whole-state save");
    require(llama_state_set_data(dst.get(), whole.data(), whole.size()) == whole.size(), "mixed whole-state restore");
    require(seq_state(dst.get()) == before, "whole restore preserves both slot layouts");
    require(same_logits(decode(src.get(), 1152, 1153, 1, 9), decode(dst.get(), 1152, 1153, 1, 9)), "whole restore continuation identical");
    require(llama_sj_kvarn_rm_floor(src.get(), 0, 1024) == 1024, "retained SWA cut remains usable after continuation");
    require(llama_memory_seq_rm(llama_get_memory(src.get()), 0, 1024, -1), "retained SWA suffix cut succeeds");
    require(memory->get_base()->seq_pos_max(0) == 1023 && memory->get_swa()->seq_pos_max(0) == 1023,
            "retained SWA cut trims both caches to the requested position");
    const auto trimmed = seq_state(src.get());
    const auto continued = decode(src.get(), 1024, 1152, 128);
    for (float v : continued) { require(std::isfinite(v), "trimmed mixed logits finite"); }
    require(llama_state_seq_set_data(src.get(), trimmed.data(), trimmed.size(), 0) == trimmed.size(), "trimmed mixed restore");
    require(seq_state(src.get()) == trimmed, "trimmed mixed saved bytes unchanged");
    require(same_logits(continued, decode(src.get(), 1024, 1152, 128)), "trimmed mixed restored continuation identical");
    printf("OK: mixed D256 SWA / D512 full SJ cache, bounded slots, wrapped sequence/whole state and rollback\n");

    for (const llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_SJ_EXACT,
            LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY }) {
        llama_context_ptr ctx(make_ctx(model, cfg));
        require(ctx != nullptr, "mixed exact context");
        auto * cache = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx.get()));
        require(cache != nullptr, "mixed exact memory");
        decode(ctx.get(), 0, 384, 128);
        const auto whole_seq = seq_state(ctx.get());
        const auto both = seq_state(ctx.get(), LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const auto partial = seq_state(ctx.get(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        require(llama_state_seq_set_data_ext(ctx.get(), partial.data(), partial.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == partial.size(), "mixed partial restore without exact suffix");
        require(seq_state(ctx.get(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == partial, "mixed partial restore preserves the window");
        require(seq_state(ctx.get(), LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == both,
                "mixed partial restore without suffix leaves the full cache alone");
        // [CKPTWIN] the masked cells behind the window are gone now, and only they
        const auto before_exact = seq_state(ctx.get());
        if (getenv("LLAMA_CKPT_SJ_WINDOW") == nullptr) {
            require(before_exact.size() < whole_seq.size(), "mixed partial restore drops the cells behind the window");
        } else {
            require(before_exact == whole_seq || atoi(getenv("LLAMA_CKPT_SJ_WINDOW")) != 0, "mixed partial restore without suffix preserves cache bytes");
        }
        const std::string path = std::string(tmp_dir) + "/sjkvarn-mixed-" + std::to_string(flags) + ".bin";
        const std::vector<llama_token> tokens = { 3, 5, 7 };
        std::vector<llama_token> loaded(tokens.size());
        size_t n_loaded = 0;
        const size_t partial_size = llama_state_seq_save_file_ext(ctx.get(), path.c_str(), 0,
                tokens.data(), tokens.size(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        require(partial_size > 0, "mixed partial file save without exact suffix");
        require(llama_state_seq_load_file_ext(ctx.get(), path.c_str(), 0, loaded.data(), loaded.size(), &n_loaded,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == partial_size, "mixed partial file restore without exact suffix");
        require(n_loaded == tokens.size() && loaded == tokens, "mixed partial file prompt tokens");
        require(seq_state(ctx.get()) == before_exact, "mixed partial file without suffix preserves cache bytes");
        const auto checkpoint = seq_state(ctx.get(), flags);
        const size_t file_size = llama_state_seq_save_file_ext(ctx.get(), path.c_str(), 0, tokens.data(), tokens.size(), flags);
        require(file_size > partial_size, "mixed exact file includes full-cache suffix");
        const auto sealed = cache->get_base()->get_sj_kvarn_sealed_end();
        llama_pos pos_end = -1;
        require(llama_sj_kvarn_ckpt_sealed_end(checkpoint.data(), checkpoint.size(), &pos_end) == (int32_t) sealed,
                "mixed exact checkpoint has base seal trailer last");
        require(pos_end == 384, "mixed exact checkpoint position");
        std::vector<std::vector<float>> expected;
        for (llama_pos p = 384; p < 1024; p += 128) {
            expected.push_back(decode(ctx.get(), p, p + 128, 128, 7));
        }
        require(cache->get_base()->get_sj_kvarn_sealed_end() > sealed, "mixed exact continuation crosses seals");
        for (int reuse = 0; reuse < 4; ++reuse) {
            const auto restore_flags = reuse % 2 == 1 && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ?
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : flags;
            if (reuse < 2) {
                require(llama_state_seq_set_data_ext(ctx.get(), checkpoint.data(), checkpoint.size(), 0, restore_flags) == checkpoint.size(),
                        "mixed exact checkpoint restore");
            } else {
                n_loaded = 0;
                require(llama_state_seq_load_file_ext(ctx.get(), path.c_str(), 0, loaded.data(), loaded.size(), &n_loaded,
                        restore_flags) == file_size, "mixed exact checkpoint file restore");
                require(n_loaded == tokens.size() && loaded == tokens, "mixed exact file prompt tokens");
            }
            require(cache->get_base()->get_sj_kvarn_sealed_end() == sealed, "mixed exact restores base seal boundary");
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 384, -1), "mixed exact trim restored sequence");
            require(seq_state(ctx.get()) == before_exact, "mixed exact restores both cache bytes after slot reuse");
            for (llama_pos p = 384; p < 1024; p += 128) {
                require(same_logits(decode(ctx.get(), p, p + 128, 128, 7), expected[(p - 384)/128]),
                        "mixed exact continuation bit-identical across seals and SWA wraps");
            }
        }
        std::remove(path.c_str());
        printf("OK: mixed exact flags=%u restored from memory and file after seals and SWA wraps with identical bytes and logits\n", flags);
    }
}

static void exact_sink_case(llama_model * model) {
    const sj_cfg cfg = { "4/4 exact sink", 4, 4, GGML_TYPE_F32 };
    const auto flags = LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
    for (uint32_t n : { 1u, 33u, 119u, 120u, 127u, 128u, 129u }) {
        llama_context_ptr ctx(make_ctx(model, cfg));
        require(ctx != nullptr, "exact-sink context");
        decode(ctx.get(), 0, n, 128);
        const auto before = seq_state(ctx.get());
        const auto checkpoint = seq_state(ctx.get(), flags);
        const size_t off = sizeof(uint32_t) + sizeof(llama_seq_id);
        uint32_t magic;
        require(checkpoint.size() >= off + 8*sizeof(uint32_t), "exact checkpoint header fits");
        std::memcpy(&magic, checkpoint.data() + off, sizeof(magic));
        require(magic == LLAMA_SJ_KVARN_CKPT_MAGIC, "exact checkpoint section found");
        auto invalid = checkpoint;
        const uint32_t pending = std::max(n, 128u) + 1;
        std::memcpy(invalid.data() + off + 5*sizeof(uint32_t), &pending, sizeof(pending));
        g_last_error.clear();
        require(llama_state_seq_set_data_ext(ctx.get(), invalid.data(), invalid.size(), 0, flags) == 0,
                "pending seal beyond sink and sequence is refused");
        require(g_last_error.find("corrupt section") != std::string::npos, "invalid pending seal rejected by header validation");
        require(seq_state(ctx.get()) == before, "invalid pending seal leaves the cache unchanged");
        std::vector<std::vector<float>> expected;
        for (llama_pos p = n; p < (llama_pos) (n + 4); ++p) {
            expected.push_back(decode(ctx.get(), p, p + 1, 1, 7));
        }
        for (int reuse = 0; reuse < 2; ++reuse) {
            require(llama_state_seq_set_data_ext(ctx.get(), checkpoint.data(), checkpoint.size(), 0, flags) == checkpoint.size(),
                    "restore exact checkpoint at " + std::to_string(n));
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "trim restored sequence");
            require(seq_state(ctx.get()) == before, "exact checkpoint restores prefix bytes");
            for (llama_pos p = n; p < (llama_pos) (n + 4); ++p) {
                require(same_logits(decode(ctx.get(), p, p + 1, 1, 7), expected[p - n]),
                        "exact checkpoint continuation is bit-identical at " + std::to_string(p));
            }
        }
        // GH #297: CKMSG writes non-iSWA target checkpoints with PARTIAL_ONLY | SJ_EXACT. Restoring with
        // PARTIAL_ONLY alone parses the "SJCK" magic as a stream count; trailer-peeking restores cleanly.
        {
            const llama_state_seq_flags ck_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
            const auto ck_part = seq_state(ctx.get(), ck_flags);
            g_last_error.clear();
            require(llama_state_seq_set_data_ext(ctx.get(), ck_part.data(), ck_part.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0,
                    "GH #297: PARTIAL_ONLY alone rejects SJCK exact checkpoint");
            require(g_last_error.find(std::to_string(LLAMA_SJ_KVARN_CKPT_MAGIC) + " streams") != std::string::npos,
                    "GH #297: expected SJCK magic misread error, got: " + g_last_error);
            const bool is_exact = llama_sj_kvarn_ckpt_sealed_end(ck_part.data(), ck_part.size(), nullptr) >= 0;
            require(is_exact, "GH #297: trailer peek detects exact checkpoint");
            const llama_state_seq_flags restore_flags =
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | (is_exact ? LLAMA_STATE_SEQ_FLAGS_SJ_EXACT : 0);
            require(llama_state_seq_set_data_ext(ctx.get(), ck_part.data(), ck_part.size(), 0, restore_flags) == ck_part.size(),
                    "GH #297: restore exact checkpoint with trailer-peek flags");
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "GH #297: trim restored sequence");
            require(seq_state(ctx.get()) == before, "GH #297: exact checkpoint restores prefix bytes");
        }
        printf("OK: exact checkpoint n=%u restored twice with identical bytes and logits; invalid pending seal refused\n", n);
    }
}

// [SJLAZY] an exact checkpoint that leaves its open rows in the ring: joined with them it is the ordinary one byte for byte,
// and loaded while the ring has them, after the caller put back those it lost, or into another cache, it restores the same
// window: a cache with a sliding-window half, checkpoints as the server takes them (the window, then the open rows)
static void lazy_rows_case(llama_model * model, bool window = false) {
    const sj_cfg cfg = { "4/4 lazy rows", 4, 4, GGML_TYPE_F32 };
    const auto exact = LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | (window ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0), lazy = exact | LLAMA_STATE_SEQ_FLAGS_SJ_LAZY;
    struct rows_buf { int32_t from, to; std::vector<uint8_t> data; };
    for (uint32_t n : { 100u, 700u, 1337u }) {
        llama_context_ptr ctx(make_ctx(model, cfg)), other(make_ctx(model, cfg));
        require(ctx && other, "lazy-rows contexts");
        decode(ctx.get(), 0, n, 128);
        const auto before = seq_state(ctx.get());
        const auto full   = seq_state(ctx.get(), exact);
        const auto light  = seq_state(ctx.get(), lazy);
        uint64_t life = 0;
        int32_t  lo = -1, hi = -1;
        require(llama_sj_kvarn_rows_open(ctx.get(), 0, &life, &lo, &hi), "open rows known");
        require(hi == (int32_t) std::max(n, 128u) && light.size() < full.size() + 16, "open rows end at the sequence");

        std::vector<rows_buf> kept;
        auto copy = [&](int32_t from, int32_t to) {
            rows_buf b = { from, to, {} };
            const size_t size = llama_sj_kvarn_rows_get(ctx.get(), 0, life, from, to, nullptr, 0);
            require(size > 0, "rows are in the ring");
            b.data.resize(size);
            require(llama_sj_kvarn_rows_get(ctx.get(), 0, life, from, to, b.data.data(), size) == size, "rows copied");
            kept.push_back(std::move(b));
        };
        auto spans = [&]() {
            std::vector<llama_sj_kvarn_rows> r;
            for (const auto & b : kept) { r.push_back({ b.from, b.to, b.data.data() }); }
            return r;
        };
        auto joined = [&]() {
            const auto r = spans();
            std::vector<uint8_t> out(llama_sj_kvarn_ckpt_join(light.data(), light.size(), lo, hi, r.data(), r.size(), nullptr, 0));
            require(out.empty() || llama_sj_kvarn_ckpt_join(light.data(), light.size(), lo, hi, r.data(), r.size(), out.data(), out.size()) == out.size(), "join");
            return out;
        };
        if (hi > lo) {
            const int32_t mid = lo + (hi - lo)/3;
            if (mid > lo) {
                copy(lo, mid);
                require(joined().empty(), "a checkpoint with rows missing cannot be joined");
                copy(std::max(lo, mid - 5), hi); // overlap
                require(joined() == full, "joined from two copies");
                kept.clear();
            }
            copy(lo, hi);
            kept.clear();
        }
        if (hi == lo) {
            require(joined() == full, "joined without rows");
        }

        // The full state also carries sealed cells whose open rows the ring happens to keep (spare rows, for cutting back below the
        // sealed end). A ring that went round has fewer of them, after an ordinary checkpoint too. Everything else must be equal.
        const size_t cell = hi > lo ? llama_sj_kvarn_rows_get(ctx.get(), 0, life, lo, lo + 1, nullptr, 0) : 0;
        size_t spare_lost = 0;
        auto same_state = [&](llama_context * c, const std::string & where) {
            require(seq_state(c, exact) == full, "checkpoint taken again is the same, " + where);
            if (window) {
                return; // the whole state also has the cells behind the window, which a checkpoint leaves out
            }
            const auto now = seq_state(c);
            if (now.size() == before.size()) {
                require(now == before, "restored cache bytes, " + where);
                return;
            }
            const size_t less = before.size() - now.size();
            require(now.size() < before.size() && cell > 0 && less % cell == 0 && less/cell <= (size_t) (lo - 128),
                    "only spare rows are missing, " + where + ": " + std::to_string(now.size()) + " bytes for " + std::to_string(before.size()));
            spare_lost = std::max(spare_lost, less/cell);
        };

        const int width = 100; // not a divisor of the ring
        std::vector<std::vector<float>> expected;
        auto go_on = [&](llama_context * c, int steps, bool check) {
            for (int i = 0; i < steps; ++i) {
                const auto l = decode(c, n + i*width, n + (i + 1)*width, width, 7);
                if (!check) { expected.push_back(l); } else { require(same_logits(l, expected[i]), "continuation bit-identical, step " + std::to_string(i)); }
            }
        };
        int32_t next = lo; // rows below are copied
        for (int steps : { 1, 4, 14 }) { // the ring has 896 rows
            expected.clear();
            next = lo;
            kept.clear();
            for (int i = 0; i < steps; ++i) { // as the server does it before each batch
                const int32_t left = next < hi ? llama_sj_kvarn_rows_left(ctx.get(), 0, life, next) : INT32_MAX;
                require(left >= 0, "the rows are still there");
                if (left < width) {
                    const int32_t to = std::min(hi, next + (width - left) + 30);
                    copy(next, to);
                    next = to;
                }
                expected.push_back(decode(ctx.get(), n + i*width, n + (i + 1)*width, width, 7));
            }
            const bool lost = next > lo && llama_sj_kvarn_rows_left(ctx.get(), 0, life, lo) < 0;
            require(steps > 1 || !lost, "a short reply leaves the rows alone");
            require(steps < 14 || hi == lo || (lost && next == hi), "a long one overwrites all of them");
            for (int again = 0; again < 2; ++again) {
                if (lost && again == 0) {
                    require(llama_state_seq_set_data_ext(ctx.get(), light.data(), light.size(), 0, exact) == 0, "refused while rows are missing");
                    const auto r = spans();
                    require(!llama_sj_kvarn_rows_put(ctx.get(), 0, life, lo, hi, next, r.data(), r.size() - 1), "refused with rows missing in the copy");
                    require(llama_sj_kvarn_rows_put(ctx.get(), 0, life, lo, hi, next, r.data(), r.size()), "rows put back");
                }
                require(llama_state_seq_set_data_ext(ctx.get(), light.data(), light.size(), 0, exact) == light.size(), "lazy checkpoint restored");
                require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "trim restored sequence");
                same_state(ctx.get(), "in place, " + std::to_string(steps) + " steps, pass " + std::to_string(again));
                require(hi == lo || llama_sj_kvarn_rows_left(ctx.get(), 0, life, lo) >= 0, "the ring has the rows again");
                go_on(ctx.get(), again == 0 ? 1 : steps, true);
                if (again == 1 && steps < 14) { // back to n for the next round
                    if (lost) {
                        const auto r = spans();
                        require(llama_sj_kvarn_rows_put(ctx.get(), 0, life, lo, hi, next, r.data(), r.size()), "rows put back again");
                    }
                    require(llama_state_seq_set_data_ext(ctx.get(), light.data(), light.size(), 0, exact) == light.size(), "restored for the next round");
                    require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "trim for the next round");
                }
            }
        }
        {   // control: the ordinary checkpoint after the same reply
            llama_context_ptr plain(make_ctx(model, cfg));
            require(plain != nullptr, "control context");
            decode(plain.get(), 0, n, 128);
            go_on(plain.get(), (int) expected.size(), true);
            require(llama_state_seq_set_data_ext(plain.get(), full.data(), full.size(), 0, exact) == full.size(), "ordinary checkpoint restored");
            require(llama_memory_seq_rm(llama_get_memory(plain.get()), 0, n, -1), "trim control");
            const size_t lazy_lost = spare_lost;
            spare_lost = 0;
            same_state(plain.get(), "ordinary checkpoint");
            require((lazy_lost > 0) == (spare_lost > 0), "an ordinary checkpoint loses its spare rows in the same case: " +
                    std::to_string(lazy_lost) + " and " + std::to_string(spare_lost));
            printf("    n=%u: spare rows gone after the ring went round: lazy %zu, ordinary %zu\n", n, lazy_lost, spare_lost);
            go_on(plain.get(), (int) expected.size(), true);
        }
        // another cache that holds a longer state of the same tokens
        const auto longer = seq_state(ctx.get());
        require(llama_state_seq_set_data(other.get(), longer.data(), longer.size(), 0) == longer.size(), "state loaded elsewhere");
        if (hi > lo) {
            require(llama_sj_kvarn_rows_left(other.get(), 0, life, lo) < 0, "rows of another cache are not taken for its own");
            require(llama_state_seq_set_data_ext(other.get(), light.data(), light.size(), 0, exact) == 0, "refused in another cache without the rows");
            const auto r = spans();
            require(llama_sj_kvarn_rows_put(other.get(), 0, life, lo, hi, next, r.data(), r.size()), "rows put into another cache");
        }
        require(llama_state_seq_set_data_ext(other.get(), light.data(), light.size(), 0, exact) == light.size(), "lazy checkpoint restored elsewhere");
        require(llama_memory_seq_rm(llama_get_memory(other.get()), 0, n, -1), "trim elsewhere");
        same_state(other.get(), "elsewhere");
        go_on(other.get(), (int) expected.size(), true);
        printf("OK: lazy checkpoint n=%u, open rows [%d, %d), %zu instead of %zu bytes: joined, restored in place, after ring wraps and elsewhere\n",
                n, lo, hi, light.size(), full.size());
    }
}

#include "test-sjkvarn-compact-state.h"
#include "test-portable-env.h"

// A failed hybrid restore (e.g. mismatched n_rs_seq in the recurrent part) undoes the attention part with
// state_clear(seq): on SJ-KVaRN that must release the sequence without per-cell row writes.
// LLAMA_LSA_CKPT_KEEP: a chat that goes back to an exact checkpoint keeps sparse attention (LSA) and then computes what a chat
// that never went on from there computes: the same index rows and the same bits in every reply step, whose blocks of cells the
// index picks. Whatever cannot be shown to hold the same cells goes dense as without the switch.
static void lsa_ckpt_env(const char * dir, const char * name, uint32_t d_kv) { // name: ctest may run several of these at once
    const std::string path = std::string(dir) + "/test-sjkvarn-state" + name + ".gguf";
    ggml_context * ctx = ggml_init({ 2*n_layer*(ggml_tensor_overhead() + 16*d_kv*sizeof(float) + 64), nullptr, false });
    gguf_context * meta = gguf_init_empty();
    gguf_set_val_u32(meta, "lsa.index_dim", 16);
    for (uint32_t il = 0; il < n_layer; ++il) {
        std::mt19937 gen(il);
        std::normal_distribution<float> dis(0.0f, 1.0f);
        ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_kv, 16), * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_kv, 16);
        for (uint32_t i = 0; i < 16*d_kv; ++i) { ((float *) q->data)[i] = ((float *) k->data)[i] = dis(gen); }
        ggml_set_name(q, ("lsa." + std::to_string(il) + ".wq").c_str());
        ggml_set_name(k, ("lsa." + std::to_string(il) + ".wk").c_str());
        gguf_add_tensor(meta, q);
        gguf_add_tensor(meta, k);
    }
    require(gguf_write_to_file(meta, path.c_str(), false), "write the LSA map");
    gguf_free(meta);
    ggml_free(ctx);
    setenv("LLAMA_LSA_MAP", path.c_str(), 1);
    for (const auto & v : std::vector<std::pair<const char *, const char *>>{ { "LLAMA_LSA_MODE", "key" }, { "LLAMA_LSA_IDX_CACHE", "1" }, { "LLAMA_LSA_KEEP", "256" },
            { "LLAMA_LSA_WINDOW", "256" }, { "LLAMA_LSA_SINKS", "128" }, { "LLAMA_LSA_ADAPT", "0" }, { "LLAMA_LSA_MAX_ROWS", "16" }, { "LLAMA_LSA_CKPT_KEEP", "1" } }) {
        setenv(v.first, v.second, 1);
    }
}

// Two users, one index (no LLAMA_LSA_MULTI): the index holds the user who started last at position 0. What each change outside
// the graph does to it: a whole chat copied into the owner's slot, a cut of the owner's chat, a cut of the other chat, and a
// step of the other user. An index that stays valid must hold the rows of the cells that are there; replies are compared with
// a chat that was read from the start and with a dense one
static void lsa_two_users_case(llama_model * model, bool means) {
    const sj_cfg cfg = { "4/4 two users, one index", 4, 4, GGML_TYPE_F32 };
    const auto index = [](llama_context * c, int64_t n, int & valid) {
        const llama_kv_cache * kv = cache_of(c);
        llama_lsa_ctx_scope scope(kv);
        std::vector<uint8_t> out;
        valid = 0;
        for (const ggml_tensor * k : kv->lsa_k_tensors()) {
            llama_lsa_idx_slot slot;
            require(llama_lsa_idx_get(k, 16, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer), &slot, kv->get_size(), 1), "index of a layer");
            if (slot.valid) {
                ++valid;
                const auto rows = tget(slot.t, 0, n*slot.t->nb[1]);
                out.insert(out.end(), rows.begin(), rows.end());
            }
        }
        return out;
    };
    const auto n_valid = [&](llama_context * c) { int v; index(c, 0, v); return v; };
    const auto block_means = [](llama_context * c, int64_t b0, int64_t b1, int & valid) { // raw, of the layers that have valid ones
        const llama_kv_cache * kv = cache_of(c);
        llama_lsa_ctx_scope scope(kv);
        std::vector<uint8_t> out;
        valid = 0;
        for (const ggml_tensor * k : kv->lsa_k_tensors()) {
            llama_lsa_idx_slot slot; // llama_lsa_mean_get() makes an entry if there is none: not in a layer without an index, where it would stay empty
            require(llama_lsa_idx_get(k, 16, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer), &slot, kv->get_size(), 1), "index of a layer");
            if (!slot.valid) { continue; }
            ggml_tensor * m[2] = {}, * ring[2] = {};
            bool ok = false;
            uint64_t epoch = 0;
            require(llama_lsa_mean_get(k, k->ne[0], k->ne[0], kv->get_size()/128, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer),
                        &m[0], &m[1], &ok, &epoch, llama_lsa_cfg().ring_rows, &ring[0], &ring[1], false), "means of a layer");
            valid += ok;
            for (const ggml_tensor * t : m) {
                const auto raw = ok ? tget(t, b0*t->nb[1], (b1 - b0)*t->nb[1]) : std::vector<uint8_t>();
                out.insert(out.end(), raw.begin(), raw.end());
            }
        }
        return out;
    };
    const auto dist = [](const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) { // relative, worst step
        double worst = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = 0.0, n = 0.0;
            for (size_t j = 0; j < a[i].size(); ++j) { d += (double) (a[i][j] - b[i][j])*(a[i][j] - b[i][j]); n += (double) a[i][j]*a[i][j]; }
            worst = std::max(worst, std::sqrt(d/std::max(n, 1e-30)));
        }
        return worst;
    };
    const auto reply = [](llama_context * c, llama_pos p, int salt, llama_seq_id seq) {
        std::vector<std::vector<float>> out;
        for (int i = 0; i < 24; ++i) { const int w = 1 + (i*5) % 8; out.push_back(decode(c, p, p + w, w, salt, seq)); p += w; }
        return out;
    };
    const auto cut = [](llama_context * c, llama_seq_id seq, llama_pos p) { require(llama_memory_seq_rm(llama_get_memory(c), seq, p, -1), "cut"); };
    const auto two = [&](llama_seq_id first, llama_pos n, llama_pos at = 0, bool stop = false, int more = 0) { // both chats, the owner of the index is the other one
        llama_context_ptr c(make_ctx(model, cfg, 2));
        require(c != nullptr, "context");
        decode(c.get(), 0, n, 128, 10*first, first);
        if (at > 0) { decode(c.get(), 0, at, 128, 10*(1 - first), 1 - first); } // a piece ends at <at>
        if (!stop) { decode(c.get(), at, n, 128, 10*(1 - first) + more, 1 - first); }  // stop: the owner's chat never goes further; more: with other text
        return c;
    };
    const auto dense_from = [&](llama_context * c) { // the index goes, the cells stay (a restore of the same state would keep a valid index)
        cache_of(c)->lsa_idx_invalidate("dense reference");
        require(n_valid(c) == 0, "dense reference");
    };
    int bad = 0, done = 0;
    const auto check = [&](bool ok, const std::string & what) { printf("  %s: %s\n", ok ? "ok" : "WRONG", what.c_str()); bad += !ok; ++done; };
    const std::string kind = means ? "block means" : "no block means";
    const llama_pos n = 1100; // the ring holds 896 rows, about 768 cells are sealed
    int v = 0;
    int n_kept = 0, n_means = 0, n_same = 0; // cuts that kept the index and the block means; n_same: kept the index and have the same cache as the chat to compare with

    for (const llama_seq_id own : { 0, 1 }) { // the slot that owns the index
        const llama_seq_id oth = 1 - own;
        const char * only = getenv("SJ_TEST_CASE"); // debugging: 0 or 1
        if (only != nullptr && atoi(only) != own) { continue; }
        const std::string who = "owner in slot " + std::to_string(own) + ", " + kind + ": ";

        // the chat of the other slot is copied over the owner's
        for (const bool update : { true, false }) {
            auto ctx = two(oth, n), ref = two(oth, n), dense = two(oth, n);
            const int on = n_valid(ctx.get());
            require(on == (int) n_layer, "the owner has an index");
            for (auto * c : { ctx.get(), dense.get() }) { llama_memory_seq_cp(llama_get_memory(c), oth, own, -1, -1); }
            const int queued = n_valid(ctx.get());
            if (update) { require(llama_memory_update(ctx.get()), "copy done"); }
            const int after = n_valid(ctx.get());
            require(llama_memory_update(dense.get()), "copy done");
            dense_from(dense.get());
            llama_memory_clear(llama_get_memory(ref.get()), true);
            decode(ref.get(), 0, n, 128, 10*oth, own); // the same text, read from the start
            const auto got = reply(ctx.get(), n, 7, own), want = reply(ref.get(), n, 7, own), dns = reply(dense.get(), n, 7, own);
            const auto rows = index(ctx.get(), n, v);
            int r = 0;
            const bool same_rows = v == 0 || rows == index(ref.get(), n, r);
            printf("%scopy%s: index layers valid %d, copy queued %d, before the reply %d, after it %d; logits off by %.6f from a new chat, %.6f from dense (dense from new %.6f)\n",
                    who.c_str(), update ? "" : " without an update call", on, queued, after, v, dist(want, got), dist(dns, got), dist(want, dns));
            check(same_rows && (dist(dns, got) == 0.0 || dist(want, got) == 0.0), "copy into the owner's slot: the reply uses no rows of the old chat");
        }

        // the owner's chat goes back below the sealed cells: into a block, to an edge that is no multiple of 256, further than the ring reaches, and to a
        // multiple of 256, where index and block means stay valid in every configuration. What stays valid must be that of a chat that never went
        // beyond the cut and was read in the same pieces, and so must the reply. The cut can leave cells sealed that the other chat still has in the
        // ring; how much that alone does is measured with both chats dense. Where it is nothing, the sparse replies must have the same bits, too.
        // twin: cut the same way, but with other text beyond the cut. Its cells are sealed alike, so its reply has the same bits if nothing is left of it
        for (const auto & [start, to] : { std::pair<llama_pos, llama_pos>{ 1400, 796 }, { 1700, 1152 }, { 2300, 1152 }, { 1700, 1024 } }) {
            llama_pos from = start;
            auto ctx = two(oth, from, to), dense = two(oth, from, to), ref = two(oth, from, to, true), refd = two(oth, from, to, true), twin = two(oth, from, to, false, 3);
            for (; cache_of(ctx.get())->get_sj_kvarn_sealed_end(own) <= (uint32_t) to && from < start + 1024; from += 128) { // where the seal stands depends on the pieces
                for (auto * c : { ctx.get(), dense.get(), twin.get() }) { decode(c, from, from + 128, 128, 10*oth + (c == twin.get() ? 3 : 0), own); }
            }
            const uint32_t B = cache_of(ctx.get())->get_sj_kvarn_sealed_end(own); // 128 + n*128 cells
            const int64_t blk = to/128;
            int m0 = 0, m1 = 0, mr = 0, vr = 0;
            const auto rows0 = index(ctx.get(), to, v);
            const auto means0 = means ? block_means(ctx.get(), 0, blk, m0) : std::vector<uint8_t>();
            require(B > (uint32_t) to && to > 256 + 256 + 128, "the cut is below the sealed cells, and attention there is sparse");
            for (auto * c : { ctx.get(), dense.get(), twin.get() }) { cut(c, own, to); }
            const uint32_t B1 = cache_of(ctx.get())->get_sj_kvarn_sealed_end(own), Br = cache_of(ref.get())->get_sj_kvarn_sealed_end(own);
            const int after = n_valid(ctx.get());
            for (auto * c : { dense.get(), refd.get() }) { dense_from(c); }
            const auto answer = [&, to = to](llama_context * c) { return reply(c, to, 7, own); };
            const auto got = answer(ctx.get()), dns = answer(dense.get()), want = answer(ref.get()), wantd = answer(refd.get()), alike = answer(twin.get());
            const double off = dist(want, got), sealed = dist(wantd, dns), other = dist(alike, got); // sealed: without an index
            const auto rows1 = index(ctx.get(), to, v), rowsr = index(ref.get(), to, vr);
            const auto means1 = means ? block_means(ctx.get(), 0, blk, m1) : std::vector<uint8_t>(), meansr = means ? block_means(ref.get(), 0, blk, mr) : std::vector<uint8_t>();
            printf("%scut from %d to %d (sealed to %u, then %u, never beyond the cut %u): index layers valid after it %d, after the reply %d; means valid %d, after the reply %d (%d blocks); logits off by %.6f from a chat that never went beyond the cut (both dense: %.6f), %.6f from one with other text beyond it, %.6f from dense\n",
                    who.c_str(), (int) from, (int) to, B, B1, Br, after, v, m0, m1, (int) blk, off, sealed, other, dist(dns, got));
            require(vr == (int) n_layer && (!means || mr == (int) n_layer), "the chat that never went beyond the cut is sparse");
            check(other == 0.0, "cut of the owner's chat: nothing is left of the text beyond the cut");
            if (v == 0) {
                check(after == 0 && dist(dns, got) == 0.0, "cut of the owner's chat: the index is gone and the reply is the dense one");
            } else {
                ++n_kept;
                check(v == (int) n_layer && rows1 == rows0 && rows1 == rowsr, "cut of the owner's chat: the index rows below the cut are right");
                n_same += sealed == 0.0;
                check(sealed == 0.0 ? off == 0.0 : off <= 2*sealed, "cut of the owner's chat: the reply is that of a chat that never went beyond the cut");
            }
            if (m1 > 0) {
                ++n_means;
                check(m1 == (int) n_layer && means1 == means0 && means1 == meansr, "cut of the owner's chat: the block means below the cut are right");
            }
        }

        // the other user's chat goes back: nothing of the owner changed
        {
            const llama_pos n = 1400;
            auto ctx = two(oth, n), ref = two(oth, n);
            cut(ctx.get(), oth, (llama_pos) cache_of(ctx.get())->get_sj_kvarn_sealed_end(oth) - 100);
            const int after = n_valid(ctx.get());
            if (after == 0) { dense_from(ref.get()); }
            const double d = dist(reply(ref.get(), n, 7, own), reply(ctx.get(), n, 7, own));
            printf("%scut of the other chat: index layers valid %d, logits off by %.6f from the same chat %s\n", who.c_str(), after, d, after == 0 ? "run dense" : "without the cut");
            // with LLAMA_LSA_CKPT_KEEP=0 a cut in slot 0 drops the index of an owner in slot 1 too: it runs dense, slower but not wrong
            check((after == 0 || after == (int) n_layer) && d == 0.0, "cut of the other chat: the owner stays sparse with the same bits, or runs dense");
        }
        // and what a step of the other user does
        {
            auto ctx = two(oth, n);
            decode(ctx.get(), n, n + 1, 1, 3, oth);
            const int one = n_valid(ctx.get());
            decode(ctx.get(), n, n + 1, 1, 3, own);
            printf("%safter one token of the other user %d index layers valid, after the owner's next token %d\n", who.c_str(), one, n_valid(ctx.get()));
        }
    }
    printf("two users, %s: %d checks, %d wrong; %d cuts kept the index (%d with the same sealed cells), %d the block means\n", kind.c_str(), done, bad, n_kept, n_same, n_means);
    require(n_kept > 0 && (means ? n_means > 0 : n_same > 0), "a cut that keeps the index (and the block means), else nothing was compared");
    require(bad == 0, std::to_string(bad) + " checks failed");
}

// Trees are refused with sparse attention on every cache: the rows of a tree never reach the index, which stayed valid without them
static void lsa_tree_case(llama_model * model) {
    sj_cfg plain = { "plain F16", 4, 4, GGML_TYPE_F32 };
    plain.plain = true;
    const sj_cfg sj = { "4/4", 4, 4, GGML_TYPE_F32 };
    const int32_t parent[4] = { -1, 0, 1, 0 };
    int bad = 0;
    for (const auto & cfg : { sj, plain }) {
        llama_context_ptr ctx(make_ctx(model, cfg)), ref(make_ctx(model, cfg));
        require(ctx && ref, "contexts");
        const char * why = llama_tree1seq_unsupported(ctx.get());
        printf("%s: %s\n", cfg.name, why ? why : "trees are allowed");
        if (why != nullptr) {
            const bool ok = strstr(why, "sparse attention") != nullptr && !llama_tree1seq_set(ctx.get(), 0, parent, 4);
            bad += !ok;
            continue;
        }
        ++bad;
        // what happens without the refusal: the drawn chain is kept, no row moves
        const llama_pos n = 1000;
        for (auto * c : { ctx.get(), ref.get() }) { decode(c, 0, n, 128); }
        require(llama_tree1seq_set(ctx.get(), 0, parent, 4), "tree set");
        llama_batch b = llama_batch_init(4, 0, 1);
        b.n_tokens = 4;
        for (int j = 0; j < 4; ++j) {
            const llama_pos pos = n + (j < 3 ? j : 1);
            b.token[j] = token_at(pos, j < 3 ? 0 : 9);
            b.pos[j] = pos; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
        }
        const int rc = llama_decode(ctx.get(), b);
        llama_batch_free(b);
        require(rc == 0 && llama_tree1seq_declined(ctx.get(), 0) == nullptr, "tree decoded");
        const int32_t path[3] = { 0, 1, 2 };
        require(llama_tree1seq_commit(ctx.get(), 0, path, 3), "chain kept");
        decode(ref.get(), n, n + 3, 3);
        size_t layers = 0, valid = 0, off = 0;
        for (size_t il = 0; il < cache_of(ctx.get())->lsa_k_tensors().size(); ++il) {
            std::vector<uint8_t> rows[2];
            for (int i = 0; i < 2; ++i) {
                const llama_kv_cache * kv = cache_of(i ? ref.get() : ctx.get());
                llama_lsa_ctx_scope scope(kv);
                const ggml_tensor * k = kv->lsa_k_tensors()[il];
                llama_lsa_idx_slot slot;
                require(llama_lsa_idx_get(k, 16, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer), &slot), "index of a layer");
                if (slot.valid) { rows[i] = tget(slot.t, n*slot.t->nb[1], 3*slot.t->nb[1]); }
            }
            if (rows[1].empty()) { continue; } // the view of the stream, not a layer's own tensor
            ++layers;
            valid += !rows[0].empty();
            off   += !rows[0].empty() && rows[0] != rows[1];
        }
        require(layers == n_layer, "the chain has an index");
        printf("  after a tree whose chain is kept: %zu layers with a valid index, %zu of them with wrong rows for the kept tokens\n", valid, off);
    }
    require(bad == 0, "trees with sparse attention are refused");
}

// LLAMA_LSA_COMP=2: after going back to a checkpoint the block means and the replies have the same bits as in a chat that never
// went back, also for the block that the checkpoint cuts: the checkpoint holds its rows. Numbers of another batch split are
// printed beside it, they show that the comparison can see a difference
static void lsa_ckpt_means_case(llama_model * model) {
    const llama_state_seq_flags exact = LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
    const sj_cfg cfgs[] = { { "4/4 LSA means, 6-bit ring", 4, 4, GGML_TYPE_F32 }, { "4/4 LSA means, Q8_0 ring", 4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0 } };
    const auto dist = [](const std::vector<float> & a, const std::vector<float> & b) { // relative
        require(a.size() == b.size() && !a.empty(), "sizes");
        double d = 0.0, n = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { d += (double) (a[i] - b[i])*(a[i] - b[i]); n += (double) a[i]*a[i]; }
        return std::sqrt(d/std::max(n, 1e-30));
    };
    const char * only = getenv("SJ_TEST_CASE"); // debugging: means, or a case of lsa_ckpt_case
    for (const auto & cfg : cfgs) {
        if (only != nullptr && strcmp(only, "means") != 0) { break; }
        // means of the blocks [b0, b1) of all layers, K then V
        const auto means = [&](llama_context * c, int64_t b0, int64_t b1, int & valid) {
            const llama_kv_cache * kv = cache_of(c);
            llama_lsa_ctx_scope scope(kv);
            std::vector<float> out;
            valid = 0;
            for (const ggml_tensor * k : kv->lsa_k_tensors()) {
                ggml_tensor * m[2] = {}, * ring[2] = {};
                if (k->view_src) { continue; } // a stream of a layer: no graph uses it as key here, and asking would make an entry for it
                bool ok = false;
                uint64_t epoch = 0;
                require(llama_lsa_mean_get(k, k->ne[0], k->ne[0], kv->get_size()/128, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer),
                            &m[0], &m[1], &ok, &epoch, llama_lsa_cfg().ring_rows, &ring[0], &ring[1], false), "means of a layer");
                valid += ok;
                for (const ggml_tensor * t : m) {
                    const auto raw = tget(t, b0*t->nb[1], (b1 - b0)*t->nb[1]);
                    const size_t at = out.size();
                    out.resize(at + (b1 - b0)*t->ne[0]);
                    ggml_get_type_traits(t->type)->to_float(raw.data(), out.data() + at, (b1 - b0)*t->ne[0]);
                }
            }
            return out;
        };
        const auto reply = [](llama_context * c, llama_pos n, int salt) { // small steps, a long message, small steps
            std::vector<std::vector<float>> out;
            llama_pos p = n;
            for (int i = 0; i < 8; ++i) { const int w = 1 + (i*5) % 8; out.push_back(decode(c, p, p + w, w, salt)); p += w; }
            out.push_back(decode(c, p, p + 850, 128, salt));
            p += 850;
            for (int i = 0; i < 6; ++i) { out.push_back(decode(c, p, p + 3, 3, salt)); p += 3; }
            return out;
        };
        for (const llama_pos n : { 1281, 1344, 1407, 1408 }) { // 1, 64 and 127 rows into a block, on its edge
            llama_context_ptr ref(make_ctx(model, cfg)), other(make_ctx(model, cfg)), ctx(make_ctx(model, cfg));
            require(ref && other && ctx, "contexts");
            decode(ref.get(), 0, n, 128);
            decode(other.get(), 0, n, 100);
            decode(ctx.get(), 0, n, 128);
            int v = 0, layers = 0;
            means(ref.get(), 0, 1, layers);
            require(layers > 0, "there are block means");
            const auto ckpt = seq_state(ctx.get(), exact);
            const auto want = reply(ref.get(), n, 7);
            const auto alt  = reply(other.get(), n, 7);
            for (int back = 0; back < 2; ++back) {
                reply(ctx.get(), n, 3 + back);
                g_last_error.clear();
                require(llama_state_seq_set_data_ext(ctx.get(), ckpt.data(), ckpt.size(), 0, exact) == ckpt.size(), "checkpoint loaded: " + g_last_error);
                require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "cut to the checkpoint");
                means(ctx.get(), 0, 1, v);
                require(v == layers, "the means stay valid");
            }
            {   // the lazy form: joined with its rows it is the ordinary one, and it goes back in place
                const auto light = seq_state(ctx.get(), exact | LLAMA_STATE_SEQ_FLAGS_SJ_LAZY), now = seq_state(ctx.get(), exact);
                uint64_t life = 0;
                int32_t  lo = 0, hi = 0;
                require(llama_sj_kvarn_rows_open(ctx.get(), 0, &life, &lo, &hi), "open rows");
                std::vector<uint8_t> open(hi > lo ? llama_sj_kvarn_rows_get(ctx.get(), 0, life, lo, hi, nullptr, 0) : 0), whole(now.size());
                require(open.empty() || llama_sj_kvarn_rows_get(ctx.get(), 0, life, lo, hi, open.data(), open.size()) == open.size(), "rows copied");
                const llama_sj_kvarn_rows r = { lo, hi, open.data() };
                require(llama_sj_kvarn_ckpt_join(light.data(), light.size(), lo, hi, &r, hi > lo, whole.data(), whole.size()) == now.size() && whole == now, "joined");
                decode(ctx.get(), n, n + 5, 1, 9);
                require(llama_state_seq_set_data_ext(ctx.get(), light.data(), light.size(), 0, exact) == light.size(), "lazy checkpoint loaded");
                require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n, -1), "cut to the lazy checkpoint");
                means(ctx.get(), 0, 1, v);
                require(v == layers, "the means stay valid after a lazy checkpoint");
            }
            const auto got = reply(ctx.get(), n, 7);
            const int64_t b = n/128, e = (n + 870)/128;
            const auto below = means(ref.get(), 0, b, v);
            require(v == layers && dist(below, means(ctx.get(), 0, b, v)) == 0.0 && v == layers, "blocks below the checkpoint: same bits");
            const double cut = dist(means(ref.get(), b, b + 1, v), means(ctx.get(), b, b + 1, v)), cut_alt = dist(means(ref.get(), b, b + 1, v), means(other.get(), b, b + 1, v));
            const double up  = dist(means(ref.get(), b + 1, e, v), means(ctx.get(), b + 1, e, v)), up_alt  = dist(means(ref.get(), b + 1, e, v), means(other.get(), b + 1, e, v));
            double lg = 0.0, lg_alt = 0.0;
            for (size_t i = 0; i < want.size(); ++i) { lg = std::max(lg, dist(want[i], got[i])); lg_alt = std::max(lg_alt, dist(want[i], alt[i])); }
            printf("%s, checkpoint at %d: the block it cuts off by %.6f (another batch split %.6f), later blocks %.6f (%.6f), logits %.6f (%.6f)\n", cfg.name, (int) n, cut, cut_alt, up, up_alt, lg, lg_alt);
            require(cut == 0.0 && up == 0.0 && lg == 0.0, "same bits as a chat that never went back");
            require(up_alt > 0.0 && lg_alt > 0.0, "another batch split differs");

            // a checkpoint whose part for the means is damaged
            uint32_t part[3];
            std::memcpy(part, ckpt.data() + sizeof(uint32_t) + sizeof(llama_seq_id), sizeof(part));
            require((part[0] == LLAMA_SJ_KVARN_CKPT_CARRY_MAGIC) == (n % 128 != 0), "rows for the means only inside a block");
            if (n % 128 != 0) {
                for (int w = 0; w < 2; ++w) {
                    auto bad = ckpt;
                    const uint32_t x = w ? 0x7fffffffu : part[2] + 128;
                    std::memcpy(bad.data() + sizeof(uint32_t) + sizeof(llama_seq_id) + (w ? 1 : 2)*sizeof(uint32_t), &x, sizeof(x));
                    require(llama_state_seq_set_data_ext(ctx.get(), bad.data(), bad.size(), 0, exact) == 0, "a damaged part is refused");
                }
            }
        }
        // two short cuts without a checkpoint: rows that the first text wrote over (1408 to 1455 over 1152 to 1199, ring of 256)
        // are gone, although the chat is shorter again. The mean of block 1152 is right or there are no means
        llama_context_ptr ref(make_ctx(model, cfg)), ctx(make_ctx(model, cfg));
        require(ref && ctx, "contexts");
        decode(ref.get(), 0, 1200, 128);
        decode(ref.get(), 1200, 1290, 90, 9);
        decode(ctx.get(), 0, 1500, 128);
        require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 1300, -1), "first cut");
        decode(ctx.get(), 1300, 1350, 50, 5);
        int v = 0;
        means(ctx.get(), 0, 1, v);
        require(v > 0, "the means stay valid after a cut inside the ring");
        require(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 1200, -1), "second cut");
        decode(ctx.get(), 1200, 1290, 90, 9);
        const auto a = means(ref.get(), 9, 10, v), b = means(ctx.get(), 9, 10, v);
        printf("%s, cut at 1300 and at 1200: %d layers with means, block 1152 off by %.6f\n", cfg.name, v, dist(a, b));
        require(v == 0 || dist(a, b) < 0.01, "no mean from rows that are gone");
    }
}

static void lsa_ckpt_case(llama_model * model, bool window) {
    const sj_cfg cfg = { "4/4 LSA checkpoint", 4, 4, GGML_TYPE_F32 };
    const llama_state_seq_flags exact = LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | (window ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT : 0);
    auto kv_of = [&](llama_context * c) { return window ? dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(c))->get_base() : cache_of(c); };
    // the index rows of [0, n) of every layer that has a valid one; n = 0: only which are valid
    auto index = [&](llama_context * c, int64_t n, int & valid) {
        const llama_kv_cache * kv = kv_of(c);
        llama_lsa_ctx_scope scope(kv);
        std::vector<uint8_t> out;
        valid = 0;
        for (const ggml_tensor * k : kv->lsa_k_tensors()) {
            llama_lsa_idx_slot slot;
            require(llama_lsa_idx_get(k, 16, ggml_backend_buffer_get_type((k->view_src ? k->view_src : k)->buffer), &slot, kv->get_size(), 1), "index of a layer");
            if (slot.valid) {
                ++valid;
                const auto rows = tget(slot.t, 0, n*slot.t->nb[1]);
                out.insert(out.end(), rows.begin(), rows.end());
            }
        }
        return out;
    };
    auto n_valid = [&](llama_context * c) { int v; index(c, 0, v); return v; };
    auto back_to = [&](llama_context * c, const std::vector<uint8_t> & b, llama_pos n, llama_seq_id seq = 0) {
        g_last_error.clear();
        require(llama_state_seq_set_data_ext(c, b.data(), b.size(), seq, exact) == b.size(), "checkpoint loaded: " + g_last_error);
        require(llama_memory_seq_rm(llama_get_memory(c), seq, n, -1), "cut to the checkpoint");
    };
    auto reply = [&](llama_context * c, llama_pos n, int salt, llama_seq_id seq = 0) { // reply steps of 1 to 8 rows, then a long message and more steps
        std::vector<std::vector<float>> out;
        llama_pos p = n;
        for (int i = 0; i < 16; ++i) { const int w = 1 + (i*5) % 8; out.push_back(decode(c, p, p + w, w, salt, seq)); p += w; }
        out.push_back(decode(c, p, p + 850, 128, salt, seq)); // the ring has 896 rows
        p += 850;
        for (int i = 0; i < 6; ++i) { out.push_back(decode(c, p, p + 3, 3, salt, seq)); p += 3; }
        return out;
    };
    const llama_pos len = [] { llama_pos p = 0; for (int i = 0; i < 16; ++i) { p += 1 + (i*5) % 8; } return p + 868; }();
    const char * only = getenv("SJ_TEST_CASE"); // debugging: ckpt, cut, lazy or users
    auto run = [&](const char * name) { return only == nullptr || strcmp(only, name) == 0; };
    int layers = 0;
    // inside a block, on its edge, below the point where attention gets sparse
    for (const llama_pos n : { 1337, 1280, 1408, 300 }) {
        if (!run("ckpt")) { break; }
        llama_context_ptr ref(make_ctx(model, cfg)), ctx(make_ctx(model, cfg));
        require(ref && ctx, "contexts");
        decode(ref.get(), 0, n, 128);
        layers = n_valid(ref.get());
        require(layers > 0, "sparse attention has an index");
        const auto want = reply(ref.get(), n, 7);
        int v = 0;
        const auto want_rows = index(ref.get(), n + len, v);

        decode(ctx.get(), 0, n, 128);
        const auto saved = seq_state(ctx.get(), exact);
        for (int salt : { 3, 5 }) { // twice to the same checkpoint
            reply(ctx.get(), n, salt); // over the ring
            back_to(ctx.get(), saved, n);
            require(n_valid(ctx.get()) == layers, "the index stays valid at " + std::to_string(n));
        }
        const auto got = reply(ctx.get(), n, 7);
        for (size_t i = 0; i < got.size(); ++i) {
            require(same_logits(got[i], want[i]), "same bits as a chat that never went back, checkpoint " + std::to_string(n) + ", step " + std::to_string(i));
        }
        require(index(ctx.get(), n + len, v) == want_rows && v == layers, "same index rows");

        // a later checkpoint, then the older one: the later one is over
        const auto later = seq_state(ctx.get(), exact);
        back_to(ctx.get(), saved, n);
        require(n_valid(ctx.get()) == layers, "the older checkpoint after a later one");
        reply(ctx.get(), n, 11);
        back_to(ctx.get(), later, n + len);
        require(n_valid(ctx.get()) == 0, "cells below the checkpoint were replaced: dense");

        // without the switch, and dense against sparse: the comparison above can see a difference
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        decode(ctx.get(), 0, n, 128);
        require(n_valid(ctx.get()) == layers, "a new chat has an index again");
        const auto again = seq_state(ctx.get(), exact);
        reply(ctx.get(), n, 3);
        setenv("LLAMA_LSA_CKPT_KEEP", "0", 1);
        back_to(ctx.get(), again, n);
        require(n_valid(ctx.get()) == 0, "without the switch: dense");
        setenv("LLAMA_LSA_CKPT_KEEP", "1", 1);
        const auto dense = reply(ctx.get(), n, 7);
        size_t differ = 0;
        for (size_t i = 0; i < dense.size(); ++i) { differ += !same_logits(dense[i], want[i]); }
        require(differ > dense.size()/4, "sparse replies differ from dense ones: " + std::to_string(differ) + " of " + std::to_string(dense.size()));

        // the default: on without the variable
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        unsetenv("LLAMA_LSA_CKPT_KEEP");
        decode(ctx.get(), 0, n, 128);
        const auto unset = seq_state(ctx.get(), exact);
        reply(ctx.get(), n, 3);
        back_to(ctx.get(), unset, n);
        require(n_valid(ctx.get()) == layers, "on by default");
        setenv("LLAMA_LSA_CKPT_KEEP", "1", 1);

        // another cache (a drafter's, or a slot file of another run) and a whole state without index rows
        llama_context_ptr other(make_ctx(model, cfg));
        decode(other.get(), 0, n, 128);
        back_to(other.get(), saved, n);
        require(n_valid(other.get()) == 0, "a checkpoint of another cache: dense");
        require(n_valid(ref.get()) == layers, "the other cache keeps its own index");
        const auto whole = seq_state(ref.get());
        require(llama_state_seq_set_data_ext(ref.get(), whole.data(), whole.size(), 0, 0) == whole.size() && n_valid(ref.get()) == 0, "a whole state without index rows: dense");
        printf("OK: checkpoint at %d%s: %d index layers, %zu reply steps with the same bits, %zu of them differ from dense\n", n, window ? ", window model" : "", layers, got.size(), differ);
    }
    if (window) {
        return;
    }
    // back to the edge of a group without a checkpoint, then to an exact checkpoint made behind it. The server does the first when
    // no exact checkpoint fits. 1408 is no edge of 256 cells
    for (const llama_pos cut : { 1280, 1408 }) {
        if (!run("cut")) { break; }
        const llama_pos n = 1500;
        llama_context_ptr ref(make_ctx(model, cfg)), ctx(make_ctx(model, cfg)), cold(make_ctx(model, cfg));
        std::vector<uint8_t> saved;
        for (auto * c : { ref.get(), ctx.get() }) {
            decode(c, 0, n + 200, 128);
            require(llama_memory_seq_rm(llama_get_memory(c), 0, cut, -1), "cut at the edge of a group");
            require(n_valid(c) == (int) n_layer, "the index stays valid after a cut at " + std::to_string(cut));
            decode(c, cut, n, 128);
            saved = seq_state(c, exact);
        }
        decode(cold.get(), 0, cut, 128);
        int v = 0;
        require(index(cold.get(), cut, v) == index(ref.get(), cut, v), "the index rows below the cut are those of a new chat");
        const auto want = reply(ref.get(), n, 7);
        reply(ctx.get(), n, 5);
        back_to(ctx.get(), saved, n);
        require(n_valid(ctx.get()) == (int) n_layer, "exact checkpoint after a cut: the index stays valid");
        const auto got = reply(ctx.get(), n, 7);
        for (size_t i = 0; i < got.size(); ++i) { require(same_logits(got[i], want[i]), "exact checkpoint after a cut: same bits, step " + std::to_string(i)); }
        printf("OK: cut at %d, then a checkpoint at %d\n", cut, n);
    }
    // open rows left in the ring, or put back into it
    for (const int mode : { 0, 1, 2 }) { // 2: joined with its rows, as the server keeps one whose rows leave the ring
        if (!run("lazy")) { break; }
        const bool over = mode != 0;
        const llama_pos n = 1337;
        llama_context_ptr ref(make_ctx(model, cfg)), ctx(make_ctx(model, cfg));
        decode(ref.get(), 0, n, 128);
        const auto want = reply(ref.get(), n, 7);
        decode(ctx.get(), 0, n, 128);
        const auto light = seq_state(ctx.get(), exact | LLAMA_STATE_SEQ_FLAGS_SJ_LAZY);
        uint64_t life = 0;
        int32_t  lo = -1, hi = -1;
        require(llama_sj_kvarn_rows_open(ctx.get(), 0, &life, &lo, &hi) && hi == n, "open rows");
        std::vector<uint8_t> rows(llama_sj_kvarn_rows_get(ctx.get(), 0, life, lo, hi, nullptr, 0));
        require(llama_sj_kvarn_rows_get(ctx.get(), 0, life, lo, hi, rows.data(), rows.size()) == rows.size(), "rows copied");
        if (over) { reply(ctx.get(), n, 3); } else { decode(ctx.get(), n, n + 40, 8, 3); }
        require((llama_sj_kvarn_rows_left(ctx.get(), 0, life, lo) < 0) == over, "rows lost only behind a long reply");
        const llama_sj_kvarn_rows r = { lo, hi, rows.data() };
        auto ckpt = light;
        if (mode == 2) {
            ckpt.resize(llama_sj_kvarn_ckpt_join(light.data(), light.size(), lo, hi, &r, 1, nullptr, 0));
            require(!ckpt.empty() && llama_sj_kvarn_ckpt_join(light.data(), light.size(), lo, hi, &r, 1, ckpt.data(), ckpt.size()) == ckpt.size(), "joined");
        }
        require(mode != 1 || llama_sj_kvarn_rows_put(ctx.get(), 0, life, lo, hi, hi, &r, 1), "rows put back");
        back_to(ctx.get(), ckpt, n);
        require(n_valid(ctx.get()) == (int) n_layer, "lazy checkpoint: the index stays valid");
        const auto got = reply(ctx.get(), n, 7);
        for (size_t i = 0; i < got.size(); ++i) { require(same_logits(got[i], want[i]), "lazy checkpoint: same bits, step " + std::to_string(i)); }
        printf("OK: lazy checkpoint, rows %s\n", mode == 2 ? "joined" : over ? "put back" : "still in the ring");
    }
    // the index is dropped: a lazy checkpoint with another one at the same cell after a cut, and a load that fails at its end
    for (const llama_seq_id seq : { 0, 1 }) { // 1: the second of two users, whose index is not in stream 0
        if (!run("lazy")) { break; }
        const llama_pos n = 1000;
        llama_context_ptr ctx(make_ctx(model, cfg, 1 + seq));
        for (llama_seq_id q = 0; q <= seq; ++q) { decode(ctx.get(), 0, n, 128, 0, q); }
        const auto light = seq_state(ctx.get(), exact | LLAMA_STATE_SEQ_FLAGS_SJ_LAZY, seq);
        uint64_t life = 0;
        int32_t  lo = -1, hi = -1;
        require(llama_sj_kvarn_rows_open(ctx.get(), seq, &life, &lo, &hi) && hi == n && lo < n - 50, "open rows");
        std::vector<uint8_t> rows(llama_sj_kvarn_rows_get(ctx.get(), seq, life, lo, hi, nullptr, 0));
        require(llama_sj_kvarn_rows_get(ctx.get(), seq, life, lo, hi, rows.data(), rows.size()) == rows.size(), "rows copied");
        require(llama_memory_seq_rm(llama_get_memory(ctx.get()), seq, n - 50, -1), "cut");
        decode(ctx.get(), n - 50, n, 50, 9, seq);
        require(n_valid(ctx.get()) == (int) n_layer, "the index holds the other cells");
        seq_state(ctx.get(), exact | LLAMA_STATE_SEQ_FLAGS_SJ_LAZY, seq);
        const llama_sj_kvarn_rows r = { lo, hi, rows.data() };
        require(llama_sj_kvarn_rows_put(ctx.get(), seq, life, lo, hi, hi, &r, 1), "rows put back");
        back_to(ctx.get(), light, n, seq);
        require(n_valid(ctx.get()) == 0, "a checkpoint of the cells before the cut drops the index");

        ctx.reset(make_ctx(model, cfg, 1 + seq));
        for (llama_seq_id q = 0; q <= seq; ++q) { decode(ctx.get(), 0, n, 128, 0, q); }
        auto bad = seq_state(ctx.get(), exact, seq);
        bad[bad.size() - 1] ^= 0xff;
        decode(ctx.get(), n, n + 8, 8, 3, seq);
        require(n_valid(ctx.get()) == (int) n_layer, "index before the failed load");
        require(llama_state_seq_set_data_ext(ctx.get(), bad.data(), bad.size(), seq, exact) == 0, "a damaged checkpoint is refused");
        require(n_valid(ctx.get()) == 0, "a load that failed drops the index");
        printf("OK: another checkpoint at the same cell, a load that fails, user %d\n", (int) seq);
    }
    // two users on paged groups: the index is the one of the user who started last
    for (const bool unified : { false, true }) {
        if (!run("users")) { break; }
        const llama_pos n = 700;
        llama_context_ptr ref(make_ctx(model, cfg, 2, unified)), ctx(make_ctx(model, cfg, 2, unified));
        std::vector<uint8_t> saved[2];
        for (auto * c : { ref.get(), ctx.get() }) {
            for (llama_seq_id seq : { 0, 1 }) {
                decode(c, 0, n, 128, seq, seq);
                if (c == ctx.get()) { saved[seq] = seq_state(c, exact, seq); }
            }
        }
        const int on = n_valid(ctx.get());
        const auto want = reply(ref.get(), n, 7, 1);
        reply(ctx.get(), n, 3, 1);
        back_to(ctx.get(), saved[0], n, 0);
        require(n_valid(ctx.get()) == on, "the other user's checkpoint leaves the index alone");
        back_to(ctx.get(), saved[1], n, 1);
        require(n_valid(ctx.get()) == on, "the own checkpoint keeps it");
        const auto got = reply(ctx.get(), n, 7, 1);
        for (size_t i = 0; i < got.size(); ++i) { require(same_logits(got[i], want[i]), "two users: same bits, step " + std::to_string(i)); }
        printf("OK: two users%s: %d index layers\n", unified ? ", one pool" : "", on);
    }
}

static void failed_restore_clear_case(llama_model * model) {
    const sj_cfg cfg = { "4/4 failed-restore clear", 4, 4, GGML_TYPE_F32 };
    llama_context_ptr src(make_ctx(model, cfg)), dst(make_ctx(model, cfg)), ref(make_ctx(model, cfg));
    require(src && dst && ref, "contexts");
    decode(src.get(), 0, 2600, 128); // well past the sink + ring rows, so the old row clear wrote out of bounds
    const auto blob = seq_state(src.get());
    require(llama_state_seq_set_data(dst.get(), blob.data(), blob.size(), 0) == blob.size(), "restore");
    cache_of(dst.get())->state_clear(0);
    require(llama_memory_seq_pos_max(llama_get_memory(dst.get()), 0) == -1, "sequence released");
    require(same_logits(decode(dst.get(), 0, 1537, 128, 3), decode(ref.get(), 0, 1537, 128, 3)), "cleared cache decodes like a fresh one");
}

// --resident report: KV breakdown by host/card and the card bytes an on-device snapshot takes (split bodies are a host
// master plus card slots, so their snapshot copy belongs in RAM)
static size_t card_free(llama_model * model) {
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(model->dev_layer(0), &free, &total);
    return free;
}

static void resident_breakdown(llama_context * ctx, const char * name) {
    double host = 0.0, card = 0.0;
    std::string per;
    for (const auto & [buft, size] : cache_of(ctx)->memory_breakdown()) {
        const bool is_host = ggml_backend_buft_is_host(buft);
        (is_host ? host : card) += size/1048576.0;
        per += std::string(" ") + ggml_backend_buft_name(buft) + "=" + std::to_string(size/1048576.0).substr(0, 6) + "MiB";
    }
    printf("resident %s: KV breakdown host %.2f MiB, card %.2f MiB:%s\n", name, host, card, per.c_str());
}

static int run_case(llama_model * model, const sj_cfg & c, const std::vector<sj_cfg> & mismatches, const char * tmp_dir) {
    llama_context * src = make_ctx(model, c);
    require(src != nullptr, "source context");
    llama_context * dst = nullptr;
    llama_context * dst2 = nullptr;
    int result = 0;
    try {
        llama_kv_cache * kv_src = cache_of(src);
        require(kv_src->is_sj_kvarn(), "SJ-KVaRN cache");
        const uint32_t S = 128, G = 128;
        const uint32_t n_groups_pool = (kv_src->get_size() - S - c.tail)/G;

        // prefill past several groups, then single-token steps so the adaptive tail grows and flushes
        decode(src, 0, 1500, 128);
        decode(src, 1500, 1500 + 37, 1);
        uint32_t B0 = kv_src->get_sj_kvarn_sealed_end();
        const llama_pos N0 = 1537;
        require(B0 > S && (B0 - S) % G == 0, "records sealed before the save");
        require((N0 - B0) % G != 0, "partial tail group at the save");

        const auto blob = seq_state(src);
        const live_cache before = snapshot(src);
        const auto rec_before = records(src, n_groups_pool);
        if (c.resident) {
            resident_breakdown(src, c.name);
            const size_t free_before = card_free(model);
            const auto device_blob = seq_state(src, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            printf("resident %s: on-device snapshot took %.2f MiB of card memory\n", c.name,
                    ((double) free_before - (double) card_free(model))/1048576.0);
            decode(src, N0, N0 + 256, 128, 9);
            require(llama_state_seq_set_data_ext(src, device_blob.data(), device_blob.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == device_blob.size(), "on-device snapshot restores after further seals");
            require(seq_state(src) == blob, "on-device restore produces identical host state bytes");
            require(records(src, n_groups_pool) == rec_before, "on-device restore preserves split and full body bytes");
            const auto device_blob_reused = seq_state(src, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            llama_memory_clear(llama_get_memory(src), true);
            require(llama_state_seq_set_data_ext(src, device_blob_reused.data(), device_blob_reused.size(), 0,
                    LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == device_blob_reused.size(), "reused on-device snapshot restores after clear");
            require(seq_state(src) == blob, "reused on-device snapshot keeps identical host state bytes");
            require(records(src, n_groups_pool) == rec_before, "reused on-device snapshot keeps sealed body bytes");
        }

        dst = make_ctx(model, c);
        require(dst != nullptr, "destination context");
        decode(dst, 0, 300, 128, 7); // unrelated content that the restore must replace
        require(llama_state_seq_set_data(dst, blob.data(), blob.size(), 0) == blob.size(), "restore");
        llama_kv_cache * kv_dst = cache_of(dst);
        const live_cache after = snapshot(dst);
        require(after.B == before.B && after.N == before.N, "restored B / N");
        require(records(dst, n_groups_pool) == rec_before, "sealed records byte-identical");
        require(after.sink_k == before.sink_k && after.sink_v == before.sink_v, "sink rows byte-identical");
        require(after.f16_k == before.f16_k && after.f16_v == before.f16_v, "fp16 sink rows byte-identical");
        require(after.tail_k == before.tail_k && after.tail_v == before.tail_v, "tail rows byte-identical");
        require(descriptor(kv_dst, N0) == descriptor(kv_src, N0), "descriptor identical");
        require(seq_state(dst) == blob, "re-saved state byte-identical");

        if (std::string(c.name) == "4/4") {
            // The synthetic llama has one sequence per cell and no cell extensions.
            size_t off = 4*sizeof(uint32_t) + (size_t) N0*(sizeof(llama_pos) + sizeof(uint32_t) + sizeof(llama_seq_id));
            auto read_u32 = [&]() {
                require(off <= blob.size() && blob.size() - off >= sizeof(uint32_t), "state header fits");
                uint32_t value;
                std::memcpy(&value, blob.data() + off, sizeof(value));
                off += sizeof(value);
                return value;
            };
            require(read_u32() == 0x564b4a53u && read_u32() == 2, "SJ-KVaRN v2 state header");
            const uint32_t n_cfg = read_u32();
            off += (size_t) n_cfg*sizeof(int64_t);
            const uint32_t n_info = read_u32();
            off += (size_t) n_info*sizeof(int64_t);
            require(off <= blob.size() && blob.size() - off >= 5*sizeof(uint32_t), "SJ-KVaRN state fields fit");
            const struct { uint32_t field, value; const char * name; } corruptions[] = {
                { 1, S + 1, "misaligned previous sealed end" },
                { 2, kv_dst->get_size() + 1, "visible end beyond cache" },
                { 3, 2, "invalid draining flag" },
            };
            for (const auto & corruption : corruptions) {
                auto invalid = blob;
                std::memcpy(invalid.data() + off + corruption.field*sizeof(uint32_t), &corruption.value, sizeof(uint32_t));
                g_last_error.clear();
                require(llama_state_seq_set_data(dst, invalid.data(), invalid.size(), 0) == 0, std::string(corruption.name) + " refused");
                require(g_last_error.find("corrupt state") != std::string::npos, std::string(corruption.name) + " rejected by header validation");
                require(seq_state(dst) == blob, std::string(corruption.name) + " leaves the cache unchanged");
            }
            printf("%-14s OK: three corrupt state headers refused without changing the cache\n", c.name);
        }

        size_t tail_bytes = 0, rec_bytes = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            tail_bytes += before.tail_k[il].size() + before.tail_v[il].size() + before.sink_k[il].size() + before.sink_v[il].size() +
                          before.f16_k[il].size() + before.f16_v[il].size();
            rec_bytes += rec_before[il].size();
        }

        // continue both identically: decode steps (adaptive-tail flush), a rollback above B, a prefill ubatch
        uint32_t flushes = 0;
        uint32_t B_last = B0;
        for (llama_pos p = N0; p < N0 + 700; ++p) {
            const auto a = decode(src, p, p + 1, 1);
            const auto b = decode(dst, p, p + 1, 1);
            require(same_logits(a, b), "identical logits at step " + std::to_string(p));
            require(kv_src->get_sj_kvarn_sealed_end() == kv_dst->get_sj_kvarn_sealed_end(), "same sealed end at step " + std::to_string(p));
            if (kv_src->get_sj_kvarn_sealed_end() != B_last) { ++flushes; B_last = kv_src->get_sj_kvarn_sealed_end(); }
        }
        require(flushes > 0, "the adaptive tail flushed after the restore");
        const llama_pos n1 = N0 + 700;
        const uint32_t B1 = kv_src->get_sj_kvarn_sealed_end();
        require(B1 > S + 2*G, "body sealed past two groups");
        require(!llama_memory_seq_rm(llama_get_memory(dst), 0, S + G + 5, -1) && !llama_memory_seq_rm(llama_get_memory(src), 0, S + G + 5, -1),
                "unaligned rollback into the sealed body below the ring refused on both");
        require(llama_memory_seq_rm(llama_get_memory(src), 0, n1 - 9, -1) && llama_memory_seq_rm(llama_get_memory(dst), 0, n1 - 9, -1),
                "rollback above B on both");
        require(same_logits(decode(src, n1 - 9, n1 + 300, 128, 3), decode(dst, n1 - 9, n1 + 300, 128, 3)), "identical logits after rollback + prefill");
        require(records(src, n_groups_pool) == records(dst, n_groups_pool), "records sealed after the restore identical");
        require(seq_state(src) == seq_state(dst), "states identical after continuing");

        // whole-context state (llama_state_*) and a sequence state file
        {
            const size_t n = llama_state_get_size(src);
            std::vector<uint8_t> full(n);
            require(llama_state_get_data(src, full.data(), n) == n, "llama_state_get_data");
            dst2 = make_ctx(model, c);
            require(llama_state_set_data(dst2, full.data(), n) == n, "llama_state_set_data");
            require(seq_state(dst2) == seq_state(src), "whole-context restore identical");
            std::string fname = c.name;
            for (char & ch : fname) { if (ch == '/' || ch == ' ') ch = '_'; }
            const std::string file = std::string(tmp_dir) + "/sjkvarn-state-" + fname + ".bin";
            std::vector<llama_token> toks = { 1, 2, 3 };
            require(llama_state_seq_save_file(src, file.c_str(), 0, toks.data(), toks.size()) > 0, "llama_state_seq_save_file");
            llama_memory_clear(llama_get_memory(dst2), true);
            std::vector<llama_token> got(8);
            size_t n_got = 0;
            require(llama_state_seq_load_file(dst2, file.c_str(), 0, got.data(), got.size(), &n_got) > 0 && n_got == 3, "llama_state_seq_load_file");
            require(seq_state(dst2) == seq_state(src), "state file restore identical");
            const llama_pos n2 = n1 + 300;
            require(same_logits(decode(src, n2, n2 + 3, 1), decode(dst2, n2, n2 + 3, 1)), "identical logits after the file restore");
            std::remove(file.c_str());
            llama_free(dst2);
            dst2 = nullptr;
        }

        // mismatched configurations are refused and leave the target untouched
        int n_refused = 0;
        for (const auto & m : mismatches) {
            llama_context * other = make_ctx(model, m);
            require(other != nullptr, std::string("context ") + m.name);
            decode(other, 0, 200, 128, 5);
            const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(other), 0);
            const size_t rc = llama_state_seq_set_data(other, blob.data(), blob.size(), 0);
            const bool kept = llama_memory_seq_pos_max(llama_get_memory(other), 0) == pos_max;
            if (!m.plain) {
                require(llama_sj_kvarn_sealed_end(other) == 128, "mismatch keeps the boundary");
            }
            llama_free(other);
            if (n_refused == 0) {
                printf("%-14s   refused into %s: %s", c.name, m.name, g_last_error.c_str());
            }
            require(rc == 0, std::string("restore into ") + m.name + " refused");
            // a plain cache drops the sequence on any failed restore (upstream behaviour); SJ-KVaRN validates first
            require(kept || m.plain, std::string("refused restore into ") + m.name + " leaves the cache");
            ++n_refused;
        }
        // truncation inside the sealed body (no re-quantisation):
        //  - above the intact ring rows any position works: the groups whose staging rows are still in the ring are
        //    reopened down to floor_g(c - tail), and they re-seal later into the same records;
        //  - below them only a group boundary works (whole records dropped), the kept records are bit-identical.
        {
            llama_context * ref = make_ctx(model, c);
            llama_context * cut = make_ctx(model, c);
            decode(ref, 0, 1500, 128); decode(ref, 1500, N0, 1);
            decode(cut, 0, 1500, 128); decode(cut, 1500, N0, 1);
            llama_kv_cache * kv_cut = cache_of(cut);
            require(kv_cut->get_sj_kvarn_sealed_end() == B0, "truncation case starts at the same sealed end");
            const uint32_t cap = descriptor(kv_cut, N0)[GGML_SJKVARN_DESC_CAP];
            const uint32_t lo  = std::max<uint32_t>(S, N0 > (llama_pos) cap ? N0 - cap : 0);
            const uint32_t lo_g = S + G*((lo - S + G - 1)/G);
            auto floor_g = [&](uint32_t p) { return p <= S ? S : S + G*((p - S)/G); };
            const auto rec_ref = records(ref, n_groups_pool);
            auto prefix_same = [&](llama_context * x, uint32_t upto) {
                const auto rx = records(x, n_groups_pool);
                for (uint32_t il = 0; il < n_layer; ++il) {
                    const size_t per = rec_ref[il].size() / ((B0 - S)/G);
                    const size_t n = (size_t) (upto - S)/G*per;
                    if (rx[il].size() < n || memcmp(rx[il].data(), rec_ref[il].data(), n) != 0) return false;
                }
                return true;
            };
            uint32_t n_cut_checks = 0;
            // (1) below the intact rows: unaligned refused, aligned cut drops whole records
            if (lo_g > S + G) {
                const llama_pos c_al = lo_g - G; // a boundary below the intact rows
                require(llama_sj_kvarn_rm_floor(cut, 0, c_al + 5) == c_al && llama_sj_kvarn_rm_floor(cut, 0, c_al) == c_al, "rm_floor below the ring");
                require(!llama_memory_seq_rm(llama_get_memory(cut), 0, c_al + 5, -1), "unaligned cut below the ring refused");
                require(llama_memory_seq_pos_max(llama_get_memory(cut), 0) == N0 - 1 && kv_cut->get_sj_kvarn_sealed_end() == B0,
                        "refused cut leaves the cache");
            }
            // (2) above the intact rows: reopen
            if (lo_g + G < B0) {
                const llama_pos c_re = lo_g + G + 37; // unaligned, inside the body, rows intact
                require(llama_sj_kvarn_rm_floor(cut, 0, c_re) == c_re, "rm_floor keeps a reopenable position");
                require(llama_memory_seq_rm(llama_get_memory(cut), 0, c_re, -1), "unaligned cut inside the reopenable body");
                const uint32_t want = std::min<uint32_t>(B0, std::max<uint32_t>(lo_g, floor_g(c_re > (llama_pos) (S + c.tail) ? c_re - c.tail : S)));
                require(kv_cut->get_sj_kvarn_sealed_end() == want, "reopened down to max(lo_g, floor_g(c - tail))");
                require(llama_memory_seq_pos_max(llama_get_memory(cut), 0) == c_re - 1, "cut moves the frontier");
                require(prefix_same(cut, want), "kept records bit-identical");
                // re-decode the removed suffix; the reopened groups re-seal from the same staging rows
                decode(cut, c_re, N0, 128);
                if (c.tail_max > 0) {
                    require(llama_sj_kvarn_compress_idle(cut, 0, N0) >= 0, "idle seal");
                }
                const uint32_t reached = std::min<uint32_t>(kv_cut->get_sj_kvarn_sealed_end(), floor_g(c_re));
                require(reached > want, "reopened groups were sealed again");
                require(prefix_same(cut, reached), "reopened groups re-seal into the same records");
                n_cut_checks += 2;
                // back to the never-truncated contents for the next check
                llama_free(cut);
                cut = make_ctx(model, c);
                decode(cut, 0, 1500, 128); decode(cut, 1500, N0, 1);
                kv_cut = cache_of(cut);
            }
            // (3) group cut at a boundary below the intact rows
            {
                const llama_pos c_al = lo_g > S + G ? lo_g - G : S + G;
                require(llama_memory_seq_rm(llama_get_memory(cut), 0, c_al, -1), "aligned cut inside the body");
                require(kv_cut->get_sj_kvarn_sealed_end() == (uint32_t) std::min<llama_pos>(c_al, B0) || lo_g <= (uint32_t) c_al,
                        "group cut moves the sealed end to the boundary");
                require(prefix_same(cut, kv_cut->get_sj_kvarn_sealed_end()), "kept records bit-identical after a group cut");
                decode(cut, c_al, N0 + 40, 128);
                ++n_cut_checks;
            }
            // (4) cut at or below the sink drops every record
            require(llama_memory_seq_rm(llama_get_memory(cut), 0, 100, -1) && kv_cut->get_sj_kvarn_sealed_end() == S, "cut below the sink");
            decode(cut, 100, N0 + 40, 128);
            printf("%-14s   body truncation: ring rows intact from %u, %u cut checks passed\n", c.name, lo_g, n_cut_checks + 1);
            llama_free(ref);
            llama_free(cut);
        }

        // and a plain cache's state is refused by this SJ-KVaRN cache
        {
            sj_cfg plain = c; plain.plain = true; plain.name = "plain";
            llama_context * p = make_ctx(model, plain);
            decode(p, 0, 200, 128);
            const auto pb = seq_state(p);
            llama_free(p);
            require(llama_state_seq_set_data(dst, pb.data(), pb.size(), 0) == 0, "plain-cache state refused by the SJ-KVaRN cache");
        }
        printf("%-14s OK: saved B=%u N=%d (%u records/layer/head, %zu B records + %zu B rows, state %zu B = %.0f B/token); "
               "%u flushes after restore, %d mismatches refused\n",
               c.name, B0, N0, (B0 - S)/G, rec_bytes, tail_bytes, blob.size(), (double) blob.size()/N0, flushes, n_refused + 1);
    } catch (const std::exception & e) {
        fprintf(stderr, "%-14s FAIL: %s\n", c.name, e.what());
        result = 1;
    }
    if (dst2) llama_free(dst2);
    if (dst) llama_free(dst);
    llama_free(src);
    return result;
}

// one span of a sequence decoded inside a mixed batch
struct span { llama_seq_id seq; llama_pos from, to; int salt; };

// decode several sequences together: every batch takes up to `width` positions of every span (mixed ubatches);
// returns each span's logits at its last position
// mixed = false: the same rounds, but every span in its own llama_decode (no batch mixing)
static std::vector<std::vector<float>> decode_mixed(llama_context * ctx, std::vector<span> spans, int width, bool mixed = true) {
    std::vector<std::vector<float>> last(spans.size());
    if (!mixed) {
        for (bool any = true; any;) {
            any = false;
            for (size_t i = 0; i < spans.size(); ++i) {
                auto & sp = spans[i];
                const int m = std::min<int>(width, sp.to - sp.from);
                if (m > 0) {
                    last[i] = decode(ctx, sp.from, sp.from + m, m, sp.salt, sp.seq);
                    sp.from += m;
                    any = true;
                }
            }
        }
        return last;
    }
    for (;;) {
        llama_batch batch = llama_batch_init(width*(int) spans.size(), 0, 1);
        std::vector<int> out(spans.size(), -1);
        int n = 0;
        for (size_t i = 0; i < spans.size(); ++i) {
            auto & sp = spans[i];
            const int m = std::min<int>(width, sp.to - sp.from);
            for (int j = 0; j < m; ++j) {
                batch.token[n] = token_at(sp.from + j, sp.salt);
                batch.pos[n] = sp.from + j;
                batch.n_seq_id[n] = 1;
                batch.seq_id[n][0] = sp.seq;
                batch.logits[n] = j + 1 == m;
                if (j + 1 == m) { out[i] = n; }
                ++n;
            }
            sp.from += m;
        }
        batch.n_tokens = n;
        if (n == 0) { llama_batch_free(batch); break; }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "mixed decode");
        for (size_t i = 0; i < spans.size(); ++i) {
            if (out[i] >= 0) {
                const float * l = llama_get_logits_ith(ctx, out[i]);
                require(l != nullptr, "mixed logits present");
                last[i].assign(l, l + n_vocab);
            }
        }
    }
    return last;
}

static std::vector<uint8_t> seq_state_of(llama_context * ctx, llama_seq_id seq) {
    const size_t n = llama_state_seq_get_size_ext(ctx, seq, 0);
    require(n > 0, "llama_state_seq_get_size > 0");
    std::vector<uint8_t> buf(n);
    require(llama_state_seq_get_data_ext(ctx, buf.data(), n, seq, 0) == n, "llama_state_seq_get_data");
    return buf;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = a.size() == b.size() ? 0.0f : 1e30f;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) { m = std::max(m, std::fabs(a[i] - b[i])); }
    return m;
}


// control for the mixed-ubatch tolerance: the same mixed-vs-alone comparison on a plain f16 cache (no SJ-KVaRN)
static void plain_mixed_control(llama_model * model) {
    sj_cfg pc = { "plain f16", 0, 0, GGML_TYPE_F32 };
    pc.plain = true;
    llama_context * mx = make_ctx(model, pc, 2, false);
    llama_context * r1 = make_ctx(model, pc);
    const auto rm = decode_mixed(mx, { { 0, 0, 704, 0 }, { 1, 0, 704, 3 } }, 64);
    const auto a = decode(r1, 0, 704, 64, 3);
    printf("control: plain f16 cache, mixed ubatch vs alone: max|d| = %g\n", max_diff(rm[1], a));
    llama_free(mx); llama_free(r1);
}

// Several sequences, one stream each (paged record pool; `unified` = --kv-unified shared pool). Every sequence must
// give the logits a single-sequence context gives for the same tokens, through mixed ubatches, seals, a truncation
// into the sealed body, a per-sequence state save/restore into another sequence's stream, and seq_cp.
static int run_multi(llama_model * model, const sj_cfg & c, bool unified) {
    const std::string name = std::string(c.name) + (unified ? " x2 unified" : " x2");
    llama_context * ref0 = make_ctx(model, c);
    llama_context * ref1 = make_ctx(model, c);
    llama_context * mc   = make_ctx(model, c, 2, unified);
    llama_context * mc2  = make_ctx(model, c, 2, unified);
    int result = 0;
    try {
        require(ref0 && ref1 && mc && mc2, "contexts");
        require(cache_of(mc)->is_sj_kvarn() && cache_of(mc)->get_n_stream() == 2, "two SJ-KVaRN streams");
        const uint32_t S = 128;
        auto * m_ref0 = llama_get_memory(ref0);
        auto * m_mc   = llama_get_memory(mc);

        // Mixed ubatches change the shapes of the non-attention matmuls, whose CPU results are not batch-invariant
        // (~1e-7 differences at the first layer, with or without SJ-KVaRN), so a mixed batch is checked to a
        // tolerance in a separate context, and the exact checks interleave the sequences one decode call each.
        {
            llama_context * mx = make_ctx(model, c, 2, unified);
            llama_context * r1 = make_ctx(model, c);
            require(mx && r1, "contexts");
            const auto rm = decode_mixed(mx, { { 0, 0, 1536, 0 }, { 1, 0, 704, 3 } }, 64);
            const float d = max_diff(rm[1], decode(r1, 0, 704, 64, 3));
            require(d < 1e-3f, "mixed prefill within 1e-3 of the single sequence (max|d| " + std::to_string(d) + ")");
            // mixed multi-token ubatches with different lengths per stream (each FA node cuts the mask to its
            // stream's own n_kv: the per-stream mask view is not contiguous and is copied)
            const auto ru = decode_mixed(mx, { { 0, 1536, 1792, 0 }, { 1, 704, 960, 3 } }, 64);
            const float du = max_diff(ru[1], decode(r1, 704, 960, 64, 3));
            llama_free(mx); llama_free(r1);
            printf("%-18s mixed ubatch vs alone: max|d| = %g (equal lengths), %g (unequal lengths)\n", name.c_str(), d, du);
            require(du < 1e-3f, "mixed unequal-length chunks within 1e-3 (max|d| " + std::to_string(du) + ")");
        }
        // prefill both sequences, seq 1 shorter (span lengths are multiples of the chunk: same ubatch boundaries)
        auto r = decode_mixed(mc, { { 0, 0, 1536, 0 }, { 1, 0, 704, 3 } }, 64, false);
        require(same_logits(r[0], decode(ref0, 0, 1536, 64, 0)), "seq 0 prefill logits = single sequence");
        require(same_logits(r[1], decode(ref1, 0, 704, 64, 3)), "seq 1 prefill logits = single sequence");
        // interleaved single-token steps: the adaptive tail flushes per stream at different times
        uint32_t flush0 = 0, flush1 = 0;
        uint32_t b0 = llama_sj_kvarn_seq_sealed_end(mc, 0), b1 = llama_sj_kvarn_seq_sealed_end(mc, 1);
        for (llama_pos k = 0; k < 600; ++k) {
            r = decode_mixed(mc, { { 0, 1536 + k, 1537 + k, 0 }, { 1, 704 + k, 705 + k, 3 } }, 1, false);
            require(same_logits(r[0], decode(ref0, 1536 + k, 1537 + k, 1, 0)), "seq 0 step " + std::to_string(k));
            require(same_logits(r[1], decode(ref1, 704 + k, 705 + k, 1, 3)), "seq 1 step " + std::to_string(k));
            require(llama_sj_kvarn_seq_sealed_end(mc, 0) == llama_sj_kvarn_sealed_end(ref0), "seq 0 sealed end = single");
            require(llama_sj_kvarn_seq_sealed_end(mc, 1) == llama_sj_kvarn_sealed_end(ref1), "seq 1 sealed end = single");
            if ((uint32_t) llama_sj_kvarn_seq_sealed_end(mc, 0) != b0) { ++flush0; b0 = llama_sj_kvarn_seq_sealed_end(mc, 0); }
            if ((uint32_t) llama_sj_kvarn_seq_sealed_end(mc, 1) != b1) { ++flush1; b1 = llama_sj_kvarn_seq_sealed_end(mc, 1); }
        }
        require(flush0 > 0 && flush1 > 0, "both streams flushed");
        llama_pos n0 = 2136;
        const llama_pos n1 = 1304;

        // truncate seq 0 into its sealed body (reopen) on both, seq 1 untouched; re-prefill and continue
        const llama_pos cut = llama_sj_kvarn_rm_floor(ref0, 0, b0 - 50);
        require(llama_sj_kvarn_rm_floor(mc, 0, b0 - 50) == cut, "same rm floor");
        require(llama_memory_seq_rm(m_ref0, 0, cut, -1) && llama_memory_seq_rm(m_mc, 0, cut, -1), "truncate into the body on both");
        require(llama_sj_kvarn_seq_sealed_end(mc, 0) == llama_sj_kvarn_sealed_end(ref0), "same sealed end after the truncation");
        require(llama_sj_kvarn_seq_sealed_end(mc, 1) == (int32_t) b1, "seq 1 sealed end untouched by the truncation");
        require(same_logits(decode(mc, cut, n0, 128, 5, 0), decode(ref0, cut, n0, 128, 5)), "seq 0 re-prefill after the truncation");
        require(same_logits(decode(mc, n1, n1 + 1, 1, 3, 1), decode(ref1, n1, n1 + 1, 1, 3)), "seq 1 step after the re-prefill");

        // per-sequence state: save seq 0, restore it into seq 1 of another two-stream context that holds other data
        const auto blob = seq_state_of(mc, 0);
        decode_mixed(mc2, { { 0, 0, 900, 9 }, { 1, 0, 1700, 11 } }, 64); // mixed: content only
        require(llama_state_seq_set_data(mc2, blob.data(), blob.size(), 1) == blob.size(), "restore seq 0's state into seq 1");
        // (the per-cell meta carries the sequence id, 0 in the blob and 1 here, so compare the sizes only)
        require(seq_state_of(mc2, 1).size() == blob.size(), "re-saved state the same size");
        require(llama_sj_kvarn_seq_sealed_end(mc2, 1) == llama_sj_kvarn_seq_sealed_end(mc, 0), "restored sealed end");
        for (llama_pos k = 0; k < 300; ++k) {
            r = decode_mixed(mc2, { { 1, n0 + k, n0 + k + 1, 5 }, { 0, 900 + k, 901 + k, 9 } }, 1, false);
            const auto a = decode(ref0, n0 + k, n0 + k + 1, 1, 5);
            require(same_logits(r[0], a), "restored sequence step " + std::to_string(k));
        }

        // seq_cp: seq 1 of mc2 (the restored one) into seq 0; both continue like the single sequence
        n0 += 300;
        llama_memory_seq_rm(llama_get_memory(mc2), 0, -1, -1);
        llama_memory_seq_cp(llama_get_memory(mc2), 1, 0, -1, -1);
        const auto c1 = decode(mc2, n0, n0 + 1, 1, 5, 1);
        const auto c0 = decode(mc2, n0, n0 + 200, 128, 13, 0);
        llama_context * ref2 = make_ctx(model, c);
        require(ref2 != nullptr, "context");
        {
            const auto rb = seq_state_of(ref0, 0);
            require(llama_state_seq_set_data(ref2, rb.data(), rb.size(), 0) == rb.size(), "single restore");
        }
        const bool cp0 = same_logits(c0, decode(ref2, n0, n0 + 200, 128, 13));
        const bool cp1 = same_logits(c1, decode(ref0, n0, n0 + 1, 1, 5));
        llama_free(ref2);
        require(cp0, "seq_cp copy continues like the single sequence");
        require(cp1, "seq_cp source continues like the single sequence");
        printf("%-18s OK: interleaved prefill/steps identical (mixed within 1e-3), %u/%u flushes, truncation at %d, cross-stream restore, seq_cp\n",
               name.c_str(), flush0, flush1, cut);
        GGML_UNUSED(S);
    } catch (const std::exception & e) {
        fprintf(stderr, "%-18s FAIL: %s\n", name.c_str(), e.what());
        result = 1;
    }
    for (auto * x : { ref0, ref1, mc, mc2 }) { if (x) llama_free(x); }
    return result;
}

// Four concurrent streams on CUDA QSA CLOCK resident KV: exercises heavy cross-stream page eviction,
// concurrent mixed-width batches across all 4 sequences, interleaved exact continuation, reopened sealed
// groups on one stream while others continue, and seq_cp record sharing.
static int run_multi_resident_4x(llama_model * model, uint32_t cells, bool unified) {
    sj_cfg c = { "4/4", 4, 4, GGML_TYPE_F32 };
    c.resident = cells;
    const std::string name = std::string("4/4 res") + std::to_string(cells) + (unified ? " x4 unified" : " x4");
    llama_context * refs[4] = { nullptr, nullptr, nullptr, nullptr };
    llama_context * mc = nullptr;
    int result = 0;
    try {
        for (int s = 0; s < 4; ++s) {
            refs[s] = make_ctx(model, c);
            require(refs[s] != nullptr, "ref4 context");
        }
        mc = make_ctx(model, c, 4, unified, unified ? 8192u : 4096u);
        require(mc != nullptr, "mc4 context");
        require(cache_of(mc)->is_sj_kvarn() && cache_of(mc)->get_n_stream() == 4, "four SJ-KVaRN CLOCK streams");

        // Negative contract: non-CLOCK resident policy must refuse multi-stream cleanly.
        {
#ifdef _WIN32
            _putenv_s("GGML_CUDA_QSA_RESIDENT_CLOCK", "0");
#else
            setenv("GGML_CUDA_QSA_RESIDENT_CLOCK", "0", 1);
#endif
            g_last_error.clear();
            llama_context * bad = make_ctx(model, c, 2, false);
            const bool refused = bad == nullptr && g_last_error.find("CLOCK") != std::string::npos;
            if (bad) { llama_free(bad); }
#ifdef _WIN32
            _putenv_s("GGML_CUDA_QSA_RESIDENT_CLOCK", "");
#else
            unsetenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
#endif
            require(refused, "multi-stream non-CLOCK resident KV refused loudly");
        }

        // Simultaneous mixed prefill + multi-token verify across all 4 streams.
        {
            llama_context * mx = make_ctx(model, c, 4, unified, unified ? 8192u : 4096u);
            llama_context * r3 = make_ctx(model, c);
            require(mx && r3, "mixed 4-stream contexts");
            const auto rm = decode_mixed(mx, { { 0, 0, 1280, 1 }, { 1, 0, 1024, 3 }, { 2, 0, 768, 5 }, { 3, 0, 512, 7 } }, 32);
            const auto ref_p = decode(r3, 0, 512, 32, 7);
            const float d_pref = max_diff(rm[3], ref_p);
            const auto rv = decode_mixed(mx, { { 0, 1280, 1284, 1 }, { 1, 1024, 1028, 3 }, { 2, 768, 772, 5 }, { 3, 512, 516, 7 } }, 4);
            const auto ref_v = decode(r3, 512, 516, 4, 7);
            const float d_ver = max_diff(rv[3], ref_v);
            llama_free(mx);
            llama_free(r3);
            require(d_pref < 1e-3f && d_ver < 1e-3f,
                    "4-stream mixed CLOCK prefill/verify within 1e-3 (max|d| " + std::to_string(d_pref) + ", " + std::to_string(d_ver) + ")");
        }

        // Exact interleaved prefill and concurrent seals across all 4 streams.
        const int ends[4]   = { 1536, 1280, 1024, 768 };
        const int salts[4]  = { 1, 3, 5, 7 };
        const auto init_r = decode_mixed(mc, {
            { 0, 0, ends[0], salts[0] }, { 1, 0, ends[1], salts[1] },
            { 2, 0, ends[2], salts[2] }, { 3, 0, ends[3], salts[3] }
        }, 64, false);
        for (int s = 0; s < 4; ++s) {
            require(same_logits(init_r[s], decode(refs[s], 0, ends[s], 64, salts[s])), "4x seq " + std::to_string(s) + " prefill exact");
        }

        uint32_t flushes[4] = { 0, 0, 0, 0 };
        uint32_t bs[4];
        for (int s = 0; s < 4; ++s) { bs[s] = (uint32_t) llama_sj_kvarn_seq_sealed_end(mc, s); }
        for (llama_pos k = 0; k < 450; ++k) {
            const auto step_r = decode_mixed(mc, {
                { 0, ends[0] + k, ends[0] + k + 1, salts[0] },
                { 1, ends[1] + k, ends[1] + k + 1, salts[1] },
                { 2, ends[2] + k, ends[2] + k + 1, salts[2] },
                { 3, ends[3] + k, ends[3] + k + 1, salts[3] }
            }, 1, false);
            for (int s = 0; s < 4; ++s) {
                require(same_logits(step_r[s], decode(refs[s], ends[s] + k, ends[s] + k + 1, 1, salts[s])),
                        "4x seq " + std::to_string(s) + " step " + std::to_string(k));
                const uint32_t cur_b = (uint32_t) llama_sj_kvarn_seq_sealed_end(mc, s);
                require(cur_b == (uint32_t) llama_sj_kvarn_sealed_end(refs[s]), "4x sealed end match");
                if (cur_b != bs[s]) { ++flushes[s]; bs[s] = cur_b; }
            }
        }
        for (int s = 0; s < 4; ++s) { require(flushes[s] > 0, "4x stream " + std::to_string(s) + " flushed"); }

        // Truncate seq 2 into its sealed body; streams 0/1/3 stay intact.
        const llama_pos n2_cur = ends[2] + 450;
        const llama_pos cut2 = llama_sj_kvarn_rm_floor(refs[2], 0, bs[2] - 40);
        require(llama_sj_kvarn_rm_floor(mc, 2, bs[2] - 40) == cut2, "4x cut2 floor matches");
        require(llama_memory_seq_rm(llama_get_memory(refs[2]), 0, cut2, -1) &&
                llama_memory_seq_rm(llama_get_memory(mc), 2, cut2, -1), "4x truncate seq 2 into sealed body");
        require(same_logits(decode(mc, cut2, n2_cur, 64, 19, 2), decode(refs[2], cut2, n2_cur, 64, 19)),
                "4x seq 2 re-prefill exact");
        require(same_logits(decode(mc, ends[0] + 450, ends[0] + 451, 1, salts[0], 0),
                            decode(refs[0], ends[0] + 450, ends[0] + 451, 1, salts[0])),
                "4x seq 0 unaffected after seq 2 truncation");

        // seq_cp from stream 1 into stream 0 and continue both independently.
        const llama_pos cp_pos = ends[1] + 450;
        llama_memory_seq_rm(llama_get_memory(mc), 0, -1, -1);
        llama_memory_seq_cp(llama_get_memory(mc), 1, 0, -1, -1);
        require(same_logits(decode(mc, cp_pos, cp_pos + 2, 1, salts[1], 1),
                            decode(refs[1], cp_pos, cp_pos + 2, 1, salts[1])),
                "4x seq_cp source continues exact");
        printf("%-18s OK: 4-stream simultaneous CLOCK (flushes %u/%u/%u/%u), truncation, seq_cp\n",
               name.c_str(), flushes[0], flushes[1], flushes[2], flushes[3]);
    } catch (const std::exception & e) {
        fprintf(stderr, "%-18s FAIL: %s\n", name.c_str(), e.what());
        result = 1;
    }
    for (int s = 0; s < 4; ++s) { if (refs[s]) llama_free(refs[s]); }
    if (mc) { llama_free(mc); }
    return result;
}

// decode an image of nx x ny embeddings at position p0 as mtmd does for M-RoPE (positions p0, p0 + y, p0 + x, 0), in chunks of `width`
static void decode_image(llama_context * ctx, llama_pos p0, int nx, int ny, int width, int salt) {
    const int n = nx*ny;
    std::vector<float> embd((size_t) n*n_embd);
    std::mt19937 gen(salt);
    std::normal_distribution<float> dis(0.0f, 0.1f);
    for (auto & v : embd) v = dis(gen);
    for (int i0 = 0; i0 < n; i0 += width) {
        const int m = std::min(width, n - i0);
        std::vector<llama_pos> pos((size_t) 4*m);
        std::vector<int32_t> n_seq_id(m, 1);
        llama_seq_id seq = 0;
        std::vector<llama_seq_id *> seq_id(m, &seq);
        std::vector<int8_t> logits(m, 0);
        for (int j = 0; j < m; ++j) {
            const int i = i0 + j;
            pos[j]       = p0;
            pos[j + m]   = p0 + i/nx;
            pos[j + 2*m] = p0 + i%nx;
            pos[j + 3*m] = 0;
        }
        llama_batch batch = { m, nullptr, embd.data() + (size_t) i0*n_embd, pos.data(), n_seq_id.data(), seq_id.data(), logits.data() };
        require(llama_decode(ctx, batch) == 0, "image decode");
    }
}

// M-RoPE image prompt: the image tokens share one position and the text after the image goes on max(nx, ny) positions later.
// The cache must match a plain f16 cache, and save/restore, rollback and a cut at rm_floor inside the image must keep two caches identical.
// p_img < 128: the image starts in the sink; p_img > 128: in the sealed body, off a group boundary, so rm_floor goes below the image.
static int run_mrope(llama_model * model, const sj_cfg & c, llama_pos p_img) {
    const std::string name = std::string(c.name) + " M-RoPE " + std::to_string(p_img);
    sj_cfg pc = c;
    pc.plain = true;
    llama_context * src = make_ctx(model, c);
    llama_context * ref = make_ctx(model, pc);
    llama_context * dst = nullptr;
    int result = 0;
    try {
        require(src && ref, "contexts");
        llama_kv_cache * kv = cache_of(src);
        require(kv->is_sj_kvarn(), "SJ-KVaRN cache");
        const uint32_t S = 128, G = 128;
        const int nx = 16, ny = 12;              // 192 tokens: two ubatches of 128
        const llama_pos p_txt = p_img + nx;      // max(nx, ny) positions after the image
        const uint32_t  c_txt = p_img + nx*ny;   // first cell after the image

        // before any seal: close to a plain f16 cache (the rotated rows round differently: max|d| < 1e-3 here; ring rows taken by position give ~0.1)
        for (llama_context * x : { src, ref }) {
            decode(x, 0, p_img, 50);
            decode_image(x, p_img, nx, ny, 128, 1);
        }
        const float d_img = max_diff(decode(src, p_txt, p_txt + 240, 128), decode(ref, p_txt, p_txt + 240, 128));
        require(kv->get_sj_kvarn_sealed_end() == S, "nothing sealed yet");
        require(llama_memory_seq_pos_max(llama_get_memory(src), 0) == p_txt + 239, "last position");
        require(kv->get_cells(0).used_max_p1() == c_txt + 240, "one cell per token");
        require(d_img < 0.02f, "image prompt vs plain f16 cache (max|d| " + std::to_string(d_img) + ")");

        // seal past the image cells
        decode(src, p_txt + 240, p_txt + 1000, 128);
        const llama_pos n0 = p_txt + 1000;
        require(kv->get_sj_kvarn_sealed_end() > c_txt, "image cells sealed");

        // save, restore into a context that holds other data, continue both
        const auto blob = seq_state(src);
        dst = make_ctx(model, c);
        require(dst != nullptr, "destination context");
        decode(dst, 0, 300, 128, 7);
        require(llama_state_seq_set_data(dst, blob.data(), blob.size(), 0) == blob.size(), "restore");
        require(seq_state(dst) == blob, "re-saved state byte-identical");
        for (llama_pos p = n0; p < n0 + 20; ++p) {
            require(same_logits(decode(src, p, p + 1, 1), decode(dst, p, p + 1, 1)), "identical logits at step " + std::to_string(p));
        }
        const llama_pos n1 = n0 + 20;
        require(llama_sj_kvarn_compress_idle(src, 0, n1) >= 0 && llama_sj_kvarn_compress_idle(dst, 0, n1) >= 0, "idle seal");
        require(kv->get_sj_kvarn_sealed_end() == cache_of(dst)->get_sj_kvarn_sealed_end(), "same sealed end");

        // rollback above the sealed end
        require(llama_memory_seq_rm(llama_get_memory(src), 0, n1 - 9, -1) && llama_memory_seq_rm(llama_get_memory(dst), 0, n1 - 9, -1), "rollback");
        require(same_logits(decode(src, n1 - 9, n1 + 100, 128, 3), decode(dst, n1 - 9, n1 + 100, 128, 3)), "identical logits after the rollback");

        // the first text cell after the image is sealed, below the ring and not on a group boundary: a cut there cannot split the image,
        // so rm_floor goes to the image start, or below it to the group boundary when the image starts inside the body
        const llama_pos want = p_img <= (llama_pos) S ? p_img : (llama_pos) (S + G*((p_img - S)/G));
        const llama_pos f = llama_sj_kvarn_rm_floor(src, 0, p_txt);
        require(f == want && llama_sj_kvarn_rm_floor(dst, 0, p_txt) == want, "rm_floor " + std::to_string(want) + " (got " + std::to_string(f) + ")");
        require(!llama_memory_seq_rm(llama_get_memory(src), 0, p_txt, -1), "unaligned cut in the sealed body refused");
        require(llama_memory_seq_rm(llama_get_memory(src), 0, f, -1) && llama_memory_seq_rm(llama_get_memory(dst), 0, f, -1), "cut at rm_floor");
        require(kv->get_cells(0).used_max_p1() == (uint32_t) f, "cut removes the whole image");
        for (llama_context * x : { src, dst }) {
            if (f < p_img) {
                decode(x, f, p_img, 50);
            }
            decode_image(x, p_img, nx, ny, 128, 1);
        }
        require(same_logits(decode(src, p_txt, p_txt + 400, 128, 5), decode(dst, p_txt, p_txt + 400, 128, 5)), "identical logits after the cut and re-prefill");
        printf("%-18s OK: max|d| vs plain f16 %g, sealed end %u, restore, rollback, rm_floor at the image start\n",
               name.c_str(), d_img, kv->get_sj_kvarn_sealed_end());
    } catch (const std::exception & e) {
        fprintf(stderr, "%-18s FAIL: %s\n", name.c_str(), e.what());
        result = 1;
    }
    for (auto * x : { src, ref, dst }) { if (x) llama_free(x); }
    return result;
}

// EXPERIMENTAL WUSH-KV transform file: per layer AK = Had D_k, AQ = AK^-T = Had D_k^-1, AV = Had D_v, AO = AV^-1 = D_v^-1 Had
// (Had = normalized 256-pt Sylvester Hadamard, D = positive diagonal), so q.k and the attention output are preserved exactly.
static std::string write_transform(const char * dir, const char * name, uint32_t seed) {
    const uint32_t D = 256, H = 2;
    std::vector<float> had(D*D);
    for (uint32_t i = 0; i < D; ++i) for (uint32_t j = 0; j < D; ++j) {
        had[i*D + j] = (__builtin_popcount(i & j) & 1 ? -1.0f : 1.0f) / 16.0f;
    }
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dis(0.5f, 2.0f);
    const std::string path = std::string(dir) + "/" + name;
    FILE * f = fopen(path.c_str(), "wb");
    require(f != nullptr, "cannot write " + path);
    const uint32_t hdr[4] = { 1, D, H, n_layer };
    fwrite("SJWU", 1, 4, f); fwrite(hdr, 4, 4, f);
    for (int32_t il = 0; il < (int32_t) n_layer; ++il) {
        std::vector<float> dk(H*D), dv(H*D);
        for (auto & x : dk) x = dis(gen);
        for (auto & x : dv) x = dis(gen);
        std::vector<float> aq(H*D*D), ak(H*D*D), av(H*D*D), ao(H*D*D);
        for (uint32_t h = 0; h < H; ++h) for (uint32_t i = 0; i < D; ++i) for (uint32_t j = 0; j < D; ++j) {
            const size_t o = (size_t) h*D*D + i*D + j;
            ak[o] = had[i*D + j]*dk[h*D + j];
            aq[o] = had[i*D + j]/dk[h*D + j];
            av[o] = had[i*D + j]*dv[h*D + j];
            ao[o] = had[i*D + j]/dv[h*D + i];
        }
        fwrite(&il, 4, 1, f);
        for (auto * m : { &aq, &ak, &av, &ao }) fwrite(m->data(), 4, m->size(), f);
    }
    fclose(f);
    return path;
}

static void scratch_views_case(llama_model * model, sj_cfg cfg) {
    llama_context_ptr ctx(make_ctx(model, cfg));
    require(ctx != nullptr, "scratch context created");
    auto * kv = cache_of(ctx.get());
    auto * buft = ggml_backend_buffer_get_type(kv->get_k_storage(0)->buffer);
    if (getenv("SJ_TEST_GPU")) {
        auto * device = ggml_backend_buft_get_device(buft);
        require(device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU,
                "scratch views must use the requested GPU");
    }
    printf("scratch-views: %s buffer=%s\n", cfg.plain ? "plain" : "SJ-KVaRN", ggml_backend_buft_name(buft));
    constexpr uint32_t prompt_limit = 512;
    uint32_t protected_cells = prompt_limit;
    if (cfg.plain) {
        // A cold sequence in a reused cache need not occupy cells starting at zero.
        // Place a low logical position beyond the token-count loan boundary.
        llama_pos pos = 0;
        int32_t n_seq_id = 1;
        llama_seq_id seq_id = 0;
        llama_seq_id * seq_ids = &seq_id;
        llama_ubatch ubatch = {};
        ubatch.n_tokens = ubatch.n_seq_tokens = ubatch.n_seqs = ubatch.n_seqs_unq = ubatch.n_pos = 1;
        ubatch.pos = &pos;
        ubatch.n_seq_id = &n_seq_id;
        ubatch.seq_id = &seq_ids;
        llama_kv_cache::slot_info slot = {};
        slot.strm = {0};
        slot.idxs = {{768}};
        kv->apply_ubatch(slot, ubatch);
        require(kv->get_cells(0).used_max_p1() == 769, "offset physical cell fixture applied");
        protected_cells = kv->get_n_kv(slot);
        require(protected_cells == 1024, "masked attention pads beyond occupied physical cells");
    }
    for (int32_t first_unused : {2, 4}) {
        for (int32_t il = 0; il < 4; ++il) {
            for (auto * t : {kv->get_k_storage(il), kv->get_v_storage(il), cfg.plain ? nullptr : kv->get_sj_kvarn_body(il)}) {
                if (!t) { continue; }
                ggml_backend_tensor_memset(t, 0xa5, 0, ggml_nbytes(t));
            }
        }
        auto views = kv->b1_scratch_views(buft, first_unused, prompt_limit);
        require(!views.empty(), "scratch views exist");
        for (auto & view : views) { ggml_backend_buffer_clear(view.get(), 0x3c); }
        size_t touched = 0;
        for (int32_t il = 0; il < 4; ++il) {
            for (auto * t : {kv->get_k_storage(il), kv->get_v_storage(il), cfg.plain ? nullptr : kv->get_sj_kvarn_body(il)}) {
                if (!t) { continue; }
                std::vector<uint8_t> bytes(ggml_nbytes(t));
                ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                size_t protected_end = bytes.size();
                if (il >= first_unused) {
                    protected_end = 0;
                } else if (cfg.plain) {
                    protected_end = protected_cells * t->nb[1];
                } else if (t == kv->get_sj_kvarn_body(il)) {
                    // 512 cells: 128 sink cells followed by three sealed groups of 128.
                    protected_end = 3 * ggml_sj_kvarn_rec_bytes(256, 128, 4, 4) * 2;
                }
                for (size_t i = 0; i < bytes.size(); ++i) {
                    if (i < protected_end) { require(bytes[i] == 0xa5, "live KV bytes were preserved"); }
                    else if (bytes[i] == 0x3c) { ++touched; }
                    else { require(bytes[i] == 0xa5, "untouched padding preserved"); }
                }
            }
        }
        require(touched > 0, "borrowed views were written");
    }
    llama_context_ptr multi(make_ctx(model, cfg, 2));
    require(multi != nullptr, "multi scratch context created");
    require(cache_of(multi.get())->b1_scratch_views(buft, 0, 512).empty(), "multiple streams refuse borrowing");
}

static void deferred_mask_capacity_case() {
    ggml_context * ctx = ggml_init({ 1024*1024, nullptr, false });
    require(ctx != nullptr, "mask test context");
    auto * valid = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 3);
    auto * wrong_type = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3);
    auto * padded = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 10, 3);
    auto * strided = ggml_view_2d(ctx, padded, 8, 3, 10*sizeof(ggml_fp16_t), 0);
    ggml_tensor no_data = *valid;
    no_data.data = nullptr;
    require(!llama_kq_mask_deferred_set(nullptr, 8, { 0, 3, 8 }), "null mask refused");
    require(!llama_kq_mask_deferred_set(&no_data, 8, { 0, 3, 8 }), "unallocated mask refused");
    require(!llama_kq_mask_deferred_set(wrong_type, 8, { 0, 3, 8 }), "non-f16 mask refused");
    require(!llama_kq_mask_deferred_set(strided, 8, { 0, 3, 8 }), "strided mask refused");
    require(!llama_kq_mask_deferred_set(valid, 0, { 0, 0, 0 }), "zero width refused");
    require(!llama_kq_mask_deferred_set(valid, 7, { 0, 3, 7 }), "wrong width refused");
    require(!llama_kq_mask_deferred_set(valid, 8, { 0, 8 }), "missing row count refused");
    require(!llama_kq_mask_deferred_set(valid, 8, { 0, 3, 8, 8 }), "extra row count refused");
    require(!llama_kq_mask_deferred_set(valid, 8, { -1, 3, 8 }), "negative visible count refused");
    require(!llama_kq_mask_deferred_set(valid, 8, { 0, 3, 9 }), "oversized visible count refused");
    std::vector<int32_t> refused_counts;
    int64_t refused_width = 0;
    require(!llama_kq_mask_deferred_get(valid, refused_counts, &refused_width), "refused counts leave no record");
    require(!llama_kq_mask_deferred_get(nullptr, refused_counts, &refused_width), "null mask lookup refused");
    llama_kq_mask_deferred_fill_host(nullptr);
    require(llama_kq_mask_deferred_set(valid, 8, { 0, 3, 8 }), "register mask before layout change");
    auto * valid_data = static_cast<ggml_fp16_t *>(valid->data);
    std::fill(valid_data, valid_data + 24, ggml_fp32_to_fp16(1.0f));
    valid->nb[1] += sizeof(ggml_fp16_t);
    require(!llama_kq_mask_deferred_get(valid, refused_counts, &refused_width), "changed mask layout refused");
    llama_kq_mask_deferred_fill_host(valid);
    for (int i = 0; i < 24; ++i) {
        require(valid_data[i] == ggml_fp32_to_fp16(1.0f), "changed layout must not write host bytes");
    }
    valid->nb[1] -= sizeof(ggml_fp16_t);
    require(llama_kq_mask_deferred_get(valid, refused_counts, &refused_width), "layout refusal keeps pending record");
    require(refused_width == 8 && refused_counts == std::vector<int32_t>({ 0, 3, 8 }), "layout refusal keeps row counts");
    llama_kq_mask_deferred_fill_host(valid);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 8; ++c) {
            require(valid_data[r*8 + c] == ggml_fp32_to_fp16(c < refused_counts[r] ? 0.0f : -INFINITY), "restored layout mask bytes");
        }
    }
    printf("OK: changed deferred mask layout refused without host writes or lost counts\n");
    std::vector<ggml_tensor *> masks;
    for (int i = 0; i < 65; ++i) {
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 3);
        masks.push_back(mask);
        require(llama_kq_mask_deferred_set(mask, 8, { 0, 3, 8 }) == (i < 64), "full list must refuse a new deferred mask");
    }
    for (int i = 0; i < 64; ++i) {
        std::vector<int32_t> counts;
        int64_t n_kv = 0;
        require(llama_kq_mask_deferred_get(masks[i], counts, &n_kv), "pending mask must survive capacity pressure");
        require(n_kv == 8 && counts == std::vector<int32_t>({ 0, 3, 8 }), "pending counts preserved");
        llama_kq_mask_deferred_fill_host(masks[i]);
        const auto * data = static_cast<const ggml_fp16_t *>(masks[i]->data);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 8; ++c) {
                require(data[r*8 + c] == ggml_fp32_to_fp16(c < counts[r] ? 0.0f : -INFINITY), "host fallback mask bytes");
            }
        }
        require(!llama_kq_mask_deferred_get(masks[i], counts, &n_kv), "filled mask uses normal host copy");
    }
    std::vector<int32_t> counts;
    int64_t n_kv = 0;
    require(!llama_kq_mask_deferred_get(masks.back(), counts, &n_kv), "refused mask uses normal host fill");
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < 65; ++i) {
            require(llama_kq_mask_deferred_set(masks[i], 8, { 8, 1, 0 }) == (i < 64), "host-filled masks free their slots");
        }
        for (int i = 0; i < 64; ++i) {
            require(llama_kq_mask_deferred_get(masks[i], counts, &n_kv), "reused slot has new counts");
            require(n_kv == 8 && counts == std::vector<int32_t>({ 8, 1, 0 }), "old counts do not survive reuse");
            llama_kq_mask_deferred_fill_host(masks[i]);
            llama_kq_mask_deferred_fill_host(masks[i]);
            const auto * data = static_cast<const ggml_fp16_t *>(masks[i]->data);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 8; ++c) {
                    require(data[r*8 + c] == ggml_fp32_to_fp16(c < counts[r] ? 0.0f : -INFINITY), "reused host mask bytes");
                }
            }
            require(!llama_kq_mask_deferred_get(masks[i], counts, &n_kv), "completed fill retires its slot");
        }
    }
    ggml_free(ctx);
    printf("OK: host-filled mask slots reused twice with exact bytes\n");
    printf("OK: invalid deferred masks refused without using pending slots\n");
    printf("OK: 64 pending masks preserved, 65th falls back, all host mask bytes exact\n");
}

static void ple_hash_pages_case(bool windowed = false, bool bounded = false, bool coalesced = false, size_t ubatch_size = 384, int populate = 0, size_t table_offset = 0, bool file_fault = false) {
#if defined(__linux__)
    for (uint32_t n_gram : { 4, 8 }) {
        for (llama_pos pos0 : { 0, 23 }) {
            const uint32_t per_gram = 2, vocab = coalesced ? 4093 : 1021, eos = 997;
            const uint32_t n_heads = (n_gram - 1)*per_gram, n_rows = n_heads*vocab;
            const size_t ubatch = coalesced || bounded ? ubatch_size : windowed ? 1 : 256;
            size_t chunk = coalesced ? ubatch : bounded ? std::min<size_t>(256, ubatch) : 256;
            const size_t n_tokens = 3*chunk + 17, n_pages = n_rows + (table_offset != 0), size = n_pages*4096;
            require(table_offset < 4096 && (coalesced || table_offset == 0), "hash page table offset");
            if (coalesced && !bounded) {
                chunk = std::max<size_t>(256, n_tokens);
            }
            const char * tmp_dir = getenv("TMPDIR");
            std::string path = std::string(tmp_dir ? tmp_dir : ".") + "/llama-ple-window-XXXXXX";
            const bool file_backed = coalesced || file_fault;
            std::unique_ptr<char, void(*)(char *)> cleanup(file_backed ? &path[0] : nullptr, [](char * p) { unlink(p); });
            std::unique_ptr<FILE, int(*)(FILE *)> file(nullptr, fclose);
            if (file_backed) {
                const int fd = mkstemp(&path[0]);
                require(fd >= 0, "coalesced page file");
                file.reset(fdopen(fd, "w+"));
                if (!file) { close(fd); }
                require(file != nullptr && ftruncate(fd, size) == 0, "coalesced page file size");
                // Sparse tmpfs reads do not populate the page cache; use real pages and require a cold start.
                const std::vector<char> data(4096, 0x5a);
                for (size_t off = 0; off < size; off += data.size()) {
                    require(pwrite(fd, data.data(), data.size(), off) == (ssize_t) data.size(), "coalesced page file contents");
                }
                require(fsync(fd) == 0 && posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED) == 0, "coalesced page file flushed and evicted");
            }
            void * pages = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                    file_backed ? MAP_SHARED : MAP_PRIVATE | MAP_ANONYMOUS, file_backed ? fileno(file.get()) : -1, 0);
            require(pages != MAP_FAILED, "hash page mapping");
            require(madvise(pages, size, MADV_NOHUGEPAGE) == 0, "hash pages stay separate");
            if (populate || bounded) {
                require(madvise(pages, size, MADV_SEQUENTIAL) == 0, "mapped population starts with read-around enabled");
            }
            std::unique_ptr<FILE, int(*)(FILE *)> pagemap(populate ? fopen("/proc/self/pagemap", "rb") : nullptr, fclose);
            std::vector<uint64_t> ptes(populate ? n_pages : 0);
            auto read_ptes = [&]() {
                require(pagemap != nullptr && pread(fileno(pagemap.get()), ptes.data(), ptes.size()*sizeof(uint64_t),
                        ((uintptr_t) pages/4096)*sizeof(uint64_t)) == (ssize_t) (ptes.size()*sizeof(uint64_t)), "read mapped page presence bits");
            };
            if (populate) {
                read_ptes();
                for (uint64_t pte : ptes) {
                    require(!(pte & (UINT64_C(1) << 63)), "mapped pages start without page-table entries");
                }
            }
            ggml_context * ctx = ggml_init({ 1024*1024, nullptr, true });
            require(ctx != nullptr, "hash page context");
            auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, n_rows);
            table->data = (char *) pages + table_offset;
            table->buffer = ggml_backend_cpu_buffer_from_ptr(pages, size);
            require(table->buffer != nullptr, "hash page buffer");
            llama_model_ptr model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
            require(model != nullptr, "hash page model");
            model->per_layer_tok_embd = table;
            model->can_prefetch.insert(table);
            auto & hp = model->hparams;
            hp.ple_ngram_size = n_gram;
            hp.ple_n_heads = n_heads;
            hp.ple_heads_per_ngram = per_gram;
            hp.ple_eos_token_id = eos;
            for (uint32_t j = 0; j < n_gram; ++j) {
                hp.ple_layer_multipliers[j] = UINT64_C(0x9e3779b97f4a7c15) + j*UINT64_C(0xd1b54a32d192ed03);
            }
            for (uint32_t h = 0; h < n_heads; ++h) {
                hp.ple_head_offsets[h] = h*vocab;
                hp.ple_head_vocab_sizes[h] = vocab - h;
            }
            std::vector<llama_token> tokens(n_tokens);
            for (size_t i = 0; i < n_tokens; ++i) {
                tokens[i] = i % 127 == 0 ? eos : i % 131 == 0 ? LLAMA_TOKEN_NULL : (i*179 + i*i*13) % eos;
            }
            std::vector<unsigned char> expected(n_pages, 0), resident(n_pages);
            if (file_backed) {
                require(mincore(pages, size, resident.data()) == 0, "initial coalesced page residency");
                for (unsigned char page : resident) {
                    require(!(page & 1), "coalesced page file must start cold; set TMPDIR to a disk filesystem");
                }
            }
            std::vector<size_t> first_chunk(n_pages, n_tokens);
            for (size_t i = 0; i < n_tokens; ++i) {
                std::vector<llama_token> history(n_gram - 1);
                for (uint32_t s = 1; s < n_gram; ++s) {
                    history[n_gram - 1 - s] = i < s ? LLAMA_TOKEN_NULL : tokens[i - s];
                }
                std::vector<int32_t> rows(n_heads);
                llama_ple_hash_rows(hp, tokens[i], history.data(), rows.data());
                // Independent old graph formula: restart the hash for each ngram width.
                for (uint32_t g = 2; g <= n_gram; ++g) {
                    uint64_t mixed = (uint64_t) tokens[i]*hp.ple_layer_multipliers[0];
                    bool cut = false;
                    for (uint32_t s = 1; s < g; ++s) {
                        const llama_token t = history[n_gram - 1 - s];
                        cut = cut || t < 0 || t == (llama_token) eos;
                        mixed ^= (uint64_t) (cut ? (llama_token) eos : t)*hp.ple_layer_multipliers[s];
                    }
                    for (uint32_t k = 0; k < per_gram; ++k) {
                        const uint32_t h = (g - 2)*per_gram + k;
                        require(rows[h] == (int32_t) (hp.ple_head_offsets[h] + mixed % hp.ple_head_vocab_sizes[h]),
                                "incremental graph hash matches every old row index");
                    }
                }
                for (uint32_t g = 2; g <= n_gram; ++g) {
                    uint64_t mixed = (uint64_t) tokens[i]*hp.ple_layer_multipliers[0];
                    bool cut = false, known = true;
                    for (uint32_t j = 1; j < g; ++j) {
                        if (!cut && i < j && pos0 != 0) {
                            known = false;
                            break;
                        }
                        const llama_token t = cut || i < j ? (llama_token) eos : tokens[i - j];
                        cut = cut || t < 0 || t == (llama_token) eos;
                        mixed ^= (uint64_t) (cut ? (llama_token) eos : t)*hp.ple_layer_multipliers[j];
                    }
                    if (known) {
                        for (uint32_t k = 0; k < per_gram; ++k) {
                            const uint32_t h = (g - 2)*per_gram + k;
                            const size_t row = hp.ple_head_offsets[h] + mixed % hp.ple_head_vocab_sizes[h];
                            for (size_t page = row; page <= row + (table_offset != 0); ++page) {
                                expected[page] = 1;
                                first_chunk[page] = std::min(first_chunk[page], i/chunk);
                            }
                        }
                    }
                }
            }
            setenv("LLAMA_PLE_PREFETCH", "2", 1);
            setenv("LLAMA_PLE_PF_MIN", "1", 1);
            std::vector<size_t> first_read = first_chunk;
            size_t expected_reads = 0;
            if (coalesced) {
                const size_t gap = bounded ? 0 : 16;
                for (size_t c = 0; c < (n_tokens + chunk - 1)/chunk; ++c) {
                    size_t start = 0, end = 0;
                    for (size_t r = 0; r < n_pages; ++r) {
                        if (first_chunk[r] != c) { continue; }
                        if (end == 0 || r > end + gap || r - start >= 256) {
                            start = r;
                            end = r;
                        }
                        for (size_t p = end; p <= r; ++p) {
                            ++expected_reads;
                            first_read[p] = std::min(first_read[p], c);
                        }
                        end = r + 1;
                    }
                }
            }
            setenv("LLAMA_PLE_PF_MODE", coalesced ? "coalesce" : "fault", 1);
            setenv("LLAMA_PLE_PF_AHEAD", coalesced || (windowed && !bounded) ? "0" : "1000000", 1);
            setenv("LLAMA_PLE_PF_WINDOW_UBATCHES", bounded ? "1" : "0", 1);
            setenv("LLAMA_PLE_PF_COLD_THREADS", "0", 1);
            setenv("LLAMA_PLE_PF_POPULATE", std::to_string(populate).c_str(), 1);
            std::string startup;
            llama_log_set([](ggml_log_level, const char * text, void * data) {
                *static_cast<std::string *>(data) += text;
            }, &startup);
            auto pf = llama_ple_prefetch::create(*model, ubatch);
            llama_log_set(nullptr, nullptr);
            require(pf != nullptr, "hash page prefetch created");
            const std::string ahead_log = ", " + std::to_string(coalesced ? 0 : ubatch) + " tokens ahead\n";
            require(!bounded || startup.find(ahead_log) != std::string::npos,
                    "prefetch ubatch cap limits the effective token window");
            require(!coalesced || startup.find("coalesced pread") != std::string::npos, "file-backed coalescing active");
            require(!populate || startup.find("mapped reads use random-access mapping") != std::string::npos,
                    "mapped population disables mmap read-around before reading cold pages");
            if (bounded) {
                std::unique_ptr<FILE, int(*)(FILE *)> smaps(fopen("/proc/self/smaps", "r"), fclose);
                require(smaps != nullptr, "read bounded mapping advice");
                char line[4096];
                bool inside = false, random = false;
                while (fgets(line, sizeof(line), smaps.get())) {
                    unsigned long long first = 0, last = 0;
                    if (sscanf(line, "%llx-%llx", &first, &last) == 2) {
                        inside = (uintptr_t) table->data >= first && (uintptr_t) table->data < last;
                    } else if (inside && strncmp(line, "VmFlags:", 8) == 0) {
                        random = strstr(line, " rr ") && !strstr(line, " sr ");
                        break;
                    }
                }
                require(random, "bounded prefetch disables mapped read-around for fault and pread-only readers");
            }
            pf->hint(tokens.data(), tokens.size(), pos0);
            const size_t consume_size = coalesced || bounded ? std::min<size_t>(113, ubatch) : windowed ? 113 : 256;
            size_t future_checks = 0;
            for (size_t i = 0; i < n_tokens; i += consume_size) {
                const size_t count = std::min(consume_size, n_tokens - i);
                require(pf->consume(count, nullptr, 0), "hash page chunk consumed");
                require(mincore(pages, size, resident.data()) == 0, "consumed chunk residency");
                if (populate) { read_ptes(); }
                const size_t read_end = std::max(ubatch, i + count) + (bounded && !coalesced ? ubatch : 0);
                const size_t allowed = (read_end + chunk - 1)/chunk;
                for (size_t r = 0; r < n_pages; ++r) {
                    future_checks += expected[r] && first_read[r] >= allowed;
                    require(first_chunk[r] > (i + count - 1)/chunk || (resident[r] & 1), "consume waits for every page of its chunks");
                    require(!populate || first_chunk[r] > (i + count - 1)/chunk || (ptes[r] & (UINT64_C(1) << 63)),
                            "coalesced pread populates every consumed mapped page");
                    require(!windowed || first_read[r] < allowed || !(resident[r] & 1),
                            "pages beyond the bounded window stay untouched");
                }
            }
            require(!windowed || future_checks > 0, "window oracle checks unread future pages");
            std::string summary;
            llama_log_set([](ggml_log_level, const char * text, void * data) {
                if (strstr(text, "[PLEPF]") && strstr(text, " tokens: ")) {
                    *static_cast<std::string *>(data) = text;
                }
            }, &summary);
            pf->stop();
            llama_log_set(nullptr, nullptr);
            require(mincore(pages, size, resident.data()) == 0, "hash page residency");
            size_t n_expected = 0;
            for (size_t r = 0; r < n_pages; ++r) {
                require((resident[r] & 1) == (coalesced ? first_read[r] < n_tokens : expected[r]), "hash page set matches independent full hash");
                n_expected += expected[r];
            }
            require(n_expected > 0 && n_expected < n_pages, "hash test checks touched and untouched pages");
            require(!coalesced || !bounded || expected_reads == n_expected, "bounded coalescing reads each requested page once without gaps");
            const char * read_at = strstr(summary.c_str(), " ms, ");
            long long pages_read = -1;
            require(read_at && sscanf(read_at, " ms, %lld read", &pages_read) == 1, "prefetch page total logged");
            require(pages_read == (long long) (coalesced ? expected_reads : n_expected), "every requested page counted after readers join");
            if (populate == 2 || populate == 3) {
                const char * mapped_at = strstr(summary.c_str(), "; bulk mapped runs=");
                long long mapped_runs = 0;
                require(mapped_at && sscanf(mapped_at, "; bulk mapped runs=%lld", &mapped_runs) == 1 && mapped_runs > 0,
                        "bulk mapped-page path completed at least one run");
            }
            if (populate == 3) {
                const char * direct_at = strstr(summary.c_str(), "; direct mapped runs=");
                long long direct_runs = 0;
                require(direct_at && sscanf(direct_at, "; direct mapped runs=%lld", &direct_runs) == 1 && direct_runs > 0,
                        "direct mapped-page path bypassed scratch reads for at least one run");
            }
            if (bounded) {
                // Stop a partial window, then reuse the same prefetcher for a fresh call.
                for (int retry = 0; retry < 2; ++retry) {
                    pf->hint(tokens.data(), tokens.size(), pos0);
                    require(pf->consume(1, nullptr, 0), "bounded prefetch restarts after a partial-window stop");
                    pf->stop();
                }
            }
            if (coalesced) {
                if (populate == 3) {
                    size_t last_page = 0;
                    for (size_t page = 0; page < n_pages; ++page) {
                        if (first_read[page] < n_tokens) { last_page = page; }
                    }
                    require(ftruncate(fileno(file.get()), last_page*4096 + 1) == 0, "truncate within the last requested page");
                    pf->hint(tokens.data(), tokens.size(), pos0);
                    require(!pf->consume(tokens.size(), nullptr, 0), "direct mapping refuses an incomplete final requested page");
                    pf->stop();
                }
                require(ftruncate(fileno(file.get()), 0) == 0, "truncate prefetch file after successful reads");
                pf->hint(tokens.data(), tokens.size(), pos0);
                require(!pf->consume(tokens.size(), nullptr, 0), "incomplete file reads fall back without marking chunks ready");
                summary.clear();
                llama_log_set([](ggml_log_level, const char * text, void * data) {
                    if (strstr(text, "[PLEPF]") && strstr(text, " tokens: ")) {
                        *static_cast<std::string *>(data) = text;
                    }
                }, &summary);
                pf->stop();
                llama_log_set(nullptr, nullptr);
                const char * failed_read_at = strstr(summary.c_str(), " ms, ");
                long long failed_pages = -1;
                require(failed_read_at && sscanf(failed_read_at, " ms, %lld read", &failed_pages) == 1 && failed_pages == 0,
                        "incomplete file reads do not count successful pages");
            }
            pf.reset();
            model.reset();
            ggml_backend_buffer_free(table->buffer);
            ggml_free(ctx);
            munmap(pages, size);
        }
    }
    printf("OK: incremental 4/8-gram hashes match exact page sets across heads, EOS and call offsets\n");
    printf("OK: incremental graph hashes match every original row index with EOS and missing history\n");
    if (windowed) {
        printf("OK: batched page readers preserve exact pages and totals across short windows and a partial final batch\n");
        printf("OK: every consumed chunk has all required pages before stop joins readers\n");
    }
    if (bounded) {
        printf("OK: ubatch read-ahead cap preserves ready pages and leaves future pages untouched\n");
        printf("OK: bounded producer stops and restarts after partial-window consumes\n");
    }
    if (coalesced) {
        printf("OK: file-backed coalescing obeys ubatch windows, exact run pages and read totals\n");
        printf("OK: truncated prefetch reads fall back without completed chunks or page counts\n");
    }
    if (populate) {
        printf("OK: consumed coalesced pages have mapped page-table entries before stop\n");
    }
#else
    printf("SKIP: hash page test needs Linux\n");
#endif
}

static void ple_wide_rows_case() {
#if defined(__linux__)
    for (int width : { 2048, 4096, 65536, 65793 }) {
        const size_t n_tokens = width >= 65536 ? 65 : 3*256 + 17;
        const size_t size = ((n_tokens*width*sizeof(float) + 128 + 4095)/4096)*4096;
        void * pages = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(pages != MAP_FAILED, "wide prefetch pages");
        require(madvise(pages, size, MADV_NOHUGEPAGE) == 0, "wide prefetch uses separate pages");
        ggml_context * ctx = ggml_init({ 1024*1024, nullptr, true });
        require(ctx != nullptr, "wide prefetch context");
        auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_tokens);
        table->data = static_cast<char *>(pages) + 128;
        table->buffer = ggml_backend_cpu_buffer_from_ptr(pages, size);
        require(table->buffer != nullptr, "wide prefetch host buffer");
        llama_model_ptr model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        require(model != nullptr, "wide prefetch model");
        model->per_layer_tok_embd = table;
        model->can_prefetch.insert(table);
        model->hparams.ple_n_heads = 1;
        model->hparams.ple_ngram_size = 2;
        model->hparams.ple_heads_per_ngram = 1;
        model->hparams.ple_eos_token_id = n_tokens - 1;
        model->hparams.ple_layer_multipliers.fill(0);
        model->hparams.ple_layer_multipliers[0] = 1;
        model->hparams.ple_head_vocab_sizes[0] = n_tokens;
        model->hparams.ple_head_offsets[0] = 0;
        std::vector<llama_token> tokens(n_tokens);
        for (size_t i = 0; i < n_tokens; ++i) {
            tokens[i] = i;
        }
        setenv("LLAMA_PLE_PREFETCH", "1", 1);
        setenv("LLAMA_PLE_PF_MIN", "1", 1);
        setenv("LLAMA_PLE_PF_MODE", "fault", 1);
        setenv("LLAMA_PLE_PF_AHEAD", "1000000", 1);
        setenv("LLAMA_PLE_PF_COLD_THREADS", "0", 1);
        auto & hp = model->hparams;
        require(!llama_ple_prefetch::create(*model, 0), "prefetch refuses a zero-token ubatch before starting readers");
        hp.ple_ngram_size = hp.ple_layer_multipliers.size() + 1;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses excess ngram width");
        hp.ple_ngram_size = 2;
        hp.ple_n_heads = hp.ple_head_vocab_sizes.size() + 1;
        hp.ple_heads_per_ngram = hp.ple_n_heads;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses excess heads");
        hp.ple_n_heads = 1;
        hp.ple_heads_per_ngram = 0;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses zero heads per ngram");
        hp.ple_heads_per_ngram = 2;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses mismatched head count");
        hp.ple_heads_per_ngram = UINT32_MAX;
        hp.ple_ngram_size = 3;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch checks head product without wrapping");
        hp.ple_ngram_size = 2;
        hp.ple_heads_per_ngram = 1;
        hp.ple_head_vocab_sizes[0] = 0;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses zero vocab size");
        hp.ple_head_vocab_sizes[0] = n_tokens;
        hp.ple_head_offsets[0] = 1;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses rows past table end");
        hp.ple_head_offsets[0] = UINT32_MAX;
        hp.ple_head_vocab_sizes[0] = UINT32_MAX;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch checks row end without wrapping");
        hp.ple_head_offsets[0] = 0;
        hp.ple_head_vocab_sizes[0] = n_tokens;
        const size_t row_size = table->nb[1];
        const size_t end_offset = size - n_tokens*row_size;
        table->nb[1] = SIZE_MAX;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses row stride past host buffer");
        table->nb[1] = row_size;
        table->ne[1] = INT64_MAX;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses row span overflow");
        table->ne[1] = n_tokens;
        table->data = (void *) ((uintptr_t) pages - 1);
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses table before host buffer");
        table->data = static_cast<char *>(pages) + size;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses table at host buffer end");
        table->data = static_cast<char *>(pages) + end_offset + 1;
        require(!llama_ple_prefetch::create(*model, n_tokens), "prefetch refuses row span one byte past host buffer");
        table->data = static_cast<char *>(pages) + end_offset;
        require(llama_ple_prefetch::create(*model, n_tokens) != nullptr, "prefetch accepts row span ending at host buffer end");
        table->data = static_cast<char *>(pages) + 128;
        for (const char * minimum : { "4294967296", "4294967297", "9223372036854775807", "9223372036854775808",
                "999999999999999999999999999999999999999999999999999999999999999999" }) {
            setenv("LLAMA_PLE_PF_MIN", minimum, 1);
            auto short_call = llama_ple_prefetch::create(*model, n_tokens);
            require(short_call != nullptr, "prefetch with large minimum created");
            short_call->hint(tokens.data(), tokens.size(), 0);
            require(!short_call->consume(n_tokens, nullptr, 0), "prefetch minimum does not wrap into a short call");
        }
        setenv("LLAMA_PLE_PF_MIN", "1", 1);
        for (const char * threads : { "-9223372036854775809", "-999999999999999999999999999999999999999999999999999999999999999999" }) {
            setenv("LLAMA_PLE_PREFETCH", threads, 1);
            require(!llama_ple_prefetch::create(*model, n_tokens), "negative overflowing thread setting keeps prefetch off");
        }
        setenv("LLAMA_PLE_PREFETCH", "1", 1);
        auto pf = llama_ple_prefetch::create(*model, n_tokens);
        require(pf != nullptr, "wide row page prefetch created");
        pf->hint(tokens.data(), tokens.size(), 0);
        require(pf->consume(n_tokens, nullptr, 0), "wide row pages consumed");
        pf->stop();
        std::vector<unsigned char> resident(size/4096);
        require(mincore(pages, size, resident.data()) == 0, "wide row page residency");
        for (unsigned char page : resident) {
            require((page & 1) != 0, "every wide row page was read");
        }
        pf.reset();
        model.reset();
        ggml_backend_buffer_free(table->buffer);
        ggml_free(ctx);
        munmap(pages, size);
    }
    printf("OK: invalid prefetch ngram heads and row ranges refused\n");
    printf("OK: prefetch row spans stay within host buffer without overflow\n");
    printf("OK: large prefetch minimum does not wrap into short calls\n");
    printf("OK: out-of-range prefetch settings saturate without enabling short calls or disabled readers\n");
    printf("OK: unaligned 8KiB and 16KiB prefetch rows cover every page\n");
    printf("OK: unaligned 256KiB rows cover full bitmap words and both boundary pages\n");
    printf("OK: ragged wide rows cover mid-word starts and shared boundary pages\n");
#else
    printf("SKIP: wide prefetch page test needs Linux\n");
#endif
}

static void ple_cold_recheck_case() {
#if defined(__linux__)
    ggml_context * ctx = ggml_init({ 1024*1024, nullptr, true });
    require(ctx != nullptr, "prefetch test context");
    const size_t size = 4*4096;
    void * pages = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(pages != MAP_FAILED, "prefetch test pages");
    auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 4);
    table->data = pages;
    table->buffer = ggml_backend_cpu_buffer_from_ptr(pages, size);
    require(table->buffer != nullptr, "prefetch host buffer");
    llama_model_ptr model_owner(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    require(model_owner != nullptr, "prefetch test model");
    auto & model = *model_owner;
    model.per_layer_tok_embd = table;
    model.can_prefetch.insert(table);
    model.hparams.ple_n_heads = 1;
    model.hparams.ple_ngram_size = 2;
    model.hparams.ple_heads_per_ngram = 1;
    model.hparams.ple_eos_token_id = 3;
    model.hparams.ple_layer_multipliers.fill(0);
    model.hparams.ple_layer_multipliers[0] = 1;
    model.hparams.ple_head_vocab_sizes[0] = 4;
    model.hparams.ple_head_offsets[0] = 0;
    std::vector<llama_token> tokens(512, 0);
    std::fill(tokens.begin() + 256, tokens.end(), 1);
    setenv("LLAMA_PLE_PREFETCH", "1", 1);
    setenv("LLAMA_PLE_PF_MIN", "1", 1);
    setenv("LLAMA_PLE_PF_MODE", "fault", 1);
    setenv("LLAMA_PLE_PF_AHEAD", "1000000", 1);
    for (int mode = 0; mode < 3; ++mode) {
        require(madvise(pages, size, MADV_DONTNEED) == 0, "reset anonymous page residency");
        *(volatile char *) pages = 0;
        setenv("LLAMA_PLE_PF_RECHECK", mode == 0 ? "0" : "1", 1);
        setenv("LLAMA_PLE_PF_COLD_THREADS", mode == 2 ? "0" : "2", 1);
        std::atomic<int> boosts{0};
        llama_log_set([](ggml_log_level, const char * text, void * data) {
            if (strstr(text, "[PLEPF] cold table") && strstr(text, "readers at chunk 1")) {
                static_cast<std::atomic<int> *>(data)->fetch_add(1);
            }
        }, &boosts);
        auto pf = llama_ple_prefetch::create(model, 256);
        require(pf != nullptr, "create page-touch prefetch");
        pf->hint(tokens.data(), tokens.size(), 0);
        require(pf->consume(tokens.size(), nullptr, 0), "consume cached prefix and cold suffix");
        pf->stop();
        llama_log_set(nullptr, nullptr);
        require(boosts.load() == (mode == 1 ? 1 : 0), "late cold pages need reader boost only with recheck enabled");
    }
    ggml_backend_buffer_free(table->buffer);
    ggml_free(ctx);
    munmap(pages, size);
    printf("OK: cached first chunk, cold second chunk, recheck boost and cold-reader opt-out\n");
#else
    printf("SKIP: page residency test needs Linux\n");
#endif
}

static void padded_clear_case() {
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_ptr model(make_model(false, LLM_ARCH_LLAMA, 96));
    require(model != nullptr, "96-channel test model");
    int checked = 0;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0}) {
        for (bool shared : {false, true}) {
            llama_kv_cache cache(*model, /*no_alloc*/ false, model->hparams, type, type, false, false, true, 32, 2, 0,
                                 LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
            llama_pos pos[] = {0, 1, 2, 3};
            llama_seq_id id = 0;
            llama_seq_id * ids[] = {&id, &id, &id, &id};
            int32_t counts[] = {1, 1, 1, 1};
            llama_ubatch batch = {};
            batch.b_equal_seqs = 1;
            batch.n_tokens = batch.n_seq_tokens = 4;
            batch.n_seqs = batch.n_seqs_unq = batch.n_pos = 1;
            batch.pos = pos;
            batch.n_seq_id = counts;
            batch.seq_id = ids;
            batch.seq_id_unq = &id;
            const auto slots = cache.find_slot(batch, true);
            require(!slots.empty() && slots.size() == 4, "four allocated cells");
            cache.apply_ubatch(slots, batch);
            if (shared) cache.seq_cp(0, 1, 1, 2);
            for (uint32_t il = 0; il < n_layer; ++il) {
                for (auto * tensor : {cache.get_k_storage(il), cache.get_v_storage(il)}) {
                    require(tensor != nullptr, "K and V storage");
                    require(tensor->ne[0] == (type == GGML_TYPE_Q8_0 ? 192 : 256), "padded storage width");
                    std::vector<uint8_t> bytes(ggml_nbytes(tensor), 0xa5);
                    ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
                }
            }
            cache.state_clear(0);
            require(cache.seq_pos_max(0) == -1, "cleared sequence metadata");
            if (shared) require(cache.seq_pos_max(1) == 1, "shared cell metadata retained");
            for (uint32_t il = 0; il < n_layer; ++il) {
                for (auto * tensor : {cache.get_k_storage(il), cache.get_v_storage(il)}) {
                    const size_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
                    std::vector<uint8_t> expected(ggml_nbytes(tensor), 0xa5), actual(expected.size());
                    for (size_t i = 0; i < 4; ++i) {
                        if (shared && i == 1) continue;
                        memset(expected.data() + slots.idxs[0][i]*row_size, 0, row_size);
                    }
                    ggml_backend_tensor_get(tensor, actual.data(), 0, actual.size());
                    require(actual == expected, "full padded rows cleared; shared and unused rows unchanged");
                    ++checked;
                }
            }
        }
    }
    printf("OK: padded KV clear %d full-buffer comparisons\n", checked);
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--padded-clear") == 0) {
        try {
            padded_clear_case();
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "padded KV clear: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-populate-direct") == 0) {
        try {
            for (size_t offset : { 0, 64, 4092 }) {
                for (size_t chunk : { 384, 128, 1 }) {
                    ple_hash_pages_case(true, true, true, chunk, 3, offset);
                }
            }
            printf("OK: direct mapped-page population bypasses scratch reads with exact pages, PTEs and partial-EOF fallback\n");
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch direct populate pages: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-populate-bulk") == 0) {
        try {
            for (size_t offset : { 0, 64, 4092 }) {
                for (size_t chunk : { 384, 128, 1 }) {
                    ple_hash_pages_case(true, true, true, chunk, 2, offset);
                }
            }
            printf("OK: bulk mapped-page population preserves exact bounded pages, PTEs, totals and EOF fallback\n");
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch bulk populate pages: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-populate-unaligned") == 0) {
        try {
            for (size_t offset : { 64, 4092 }) {
                for (size_t chunk : { 384, 128, 1 }) {
                    ple_hash_pages_case(true, true, true, chunk, true, offset);
                }
            }
            printf("OK: unaligned PLE tables populate exact mapped pages within bounded windows\n");
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch unaligned populate pages: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-populate-pages") == 0) {
        try {
            for (size_t chunk : { 384, 128, 1 }) {
                ple_hash_pages_case(true, true, true, chunk, true);
            }
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch populate pages: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-read-failure") == 0) {
        try {
            ple_hash_pages_case(false, false, true);
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch read failure: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-coalesce-window") == 0) {
        try {
            for (size_t chunk : { 384, 128, 1 }) {
                ple_hash_pages_case(true, true, true, chunk);
            }
            printf("OK: coalesced windows cover 1, 128 and 384 token ubatches\n");
            printf("OK: bounded coalescing reads only requested pages without gap padding or rereads\n");
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch coalesced window: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && (strcmp(argv[1], "--ple-hash-pages") == 0 || strcmp(argv[1], "--ple-batch-pages") == 0)) {
        try {
            ple_hash_pages_case(strcmp(argv[1], "--ple-batch-pages") == 0);
            if (strcmp(argv[1], "--ple-batch-pages") == 0) {
                for (size_t ubatch : { 384, 128, 1 }) {
                    ple_hash_pages_case(true, true, false, ubatch);
                    ple_hash_pages_case(true, true, false, ubatch, 0, 0, true);
                }
                printf("OK: fault windows cover 1, 128 and 384 token ubatches without whole-chunk overreads\n");
                printf("OK: disk-backed fault windows keep future pages cold with mapped read-around disabled\n");
            }
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch hash pages: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-wide-rows") == 0) {
        try {
            ple_wide_rows_case();
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "prefetch wide rows: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--ple-cold-recheck") == 0) {
        try {
            ple_cold_recheck_case();
            return 0;
        } catch (const std::exception & e) {
            llama_log_set(nullptr, nullptr);
            fprintf(stderr, "prefetch recheck: FAIL: %s\n", e.what());
            return 1;
        }
    }
    if (argc > 1 && strcmp(argv[1], "--mask-capacity") == 0) {
        try {
            deferred_mask_capacity_case();
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "mask capacity: FAIL: %s\n", e.what());
            return 1;
        }
    }
    const bool scratch_views = argc > 1 && strcmp(argv[1], "--scratch-views") == 0;
    const bool resident = argc > 1 && strcmp(argv[1], "--resident") == 0;
    const bool mixed_swa = argc > 1 && strcmp(argv[1], "--mixed-swa") == 0;
    const bool scalar_only = argc > 1 && strcmp(argv[1], "--scalar-only") == 0;
    const bool device_bytes = argc > 1 && strcmp(argv[1], "--device-bytes") == 0;
    const bool exact_sink = argc > 1 && strcmp(argv[1], "--exact-sink") == 0;
    const bool compact = argc > 1 && strcmp(argv[1], "--compact") == 0;
    const int tmp_arg = resident || scalar_only || compact || mixed_swa ? 2 : 1;
    const char * tmp_dir = argc > tmp_arg ? argv[tmp_arg] : (getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) g_last_error = text;
    }, nullptr);
    const bool window_ckpt = argc > 1 && strcmp(argv[1], "--window-ckpt") == 0;
    if (window_ckpt) {
        setenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY", "1", 1);
    }
    const bool lsa_window = argc > 1 && strcmp(argv[1], "--lsa-ckpt-window") == 0;
    const bool lsa_users = argc > 1 && strncmp(argv[1], "--lsa-two-users", 15) == 0; // --lsa-two-users-means: with LLAMA_LSA_COMP=2
    const bool lsa_tree = argc > 1 && strcmp(argv[1], "--lsa-tree") == 0;
    const bool lsa_means = argc > 1 && strcmp(argv[1], "--lsa-ckpt-means") == 0;
    if (lsa_window || lsa_users || lsa_tree || lsa_means || (argc > 1 && strcmp(argv[1], "--lsa-ckpt") == 0)) {
        int result = 0;
        setvbuf(stdout, nullptr, _IOLBF, 0);
        llama_model * m = nullptr;
        try {
            lsa_ckpt_env(argc > 2 ? argv[2] : tmp_dir, argv[1], lsa_window ? 256 : 512); // before the first context: read once
            if (lsa_window) { setenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY", "1", 1); setenv("LLAMA_SJKV_GLIM_HALF", "1", 1); }
            const bool means = lsa_users && strcmp(argv[1], "--lsa-two-users-means") == 0;
            if (lsa_users) { unsetenv("LLAMA_LSA_CKPT_KEEP"); }
            if (means || lsa_means) { setenv("LLAMA_LSA_COMP", "2", 1); setenv("LLAMA_LSA_BLOCK", "128", 1); setenv("LLAMA_LSA_RING_ROWS", "256", 1); setenv("LLAMA_LSA_MEAN_Q8", "1", 1); }
            m = lsa_window ? make_model(false, LLM_ARCH_MUSE_GLIMMER, 128) : make_model();
            require(m != nullptr, "model");
            if (lsa_users) { lsa_two_users_case(m, means); } else if (lsa_tree) { lsa_tree_case(m); } else {
                if (lsa_means) { lsa_ckpt_means_case(m); }
                lsa_ckpt_case(m, lsa_window);
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "LSA checkpoint: FAIL: %s (%s)\n", e.what(), g_last_error.c_str());
            result = 1;
        }
        llama_model_free(m);
        llama_backend_free();
        return result;
    }
    const bool lazy_swa = argc > 1 && strcmp(argv[1], "--lazy-rows-swa") == 0;
    if (lazy_swa) {
        setenv("LLAMA_CKPT_SJ_LAZY_SWA", "1", 1);
    }
    llama_model * model = window_ckpt ? make_model(false, LLM_ARCH_MUSE_GLIMMER, 128) : make_model(resident, mixed_swa || lazy_swa ? LLM_ARCH_GEMMA4 : LLM_ARCH_LLAMA);
    if (!model) {
        fprintf(stderr, "model init failed\n");
        return 1;
    }

    const sj_cfg s44  = { "4/4",        4, 4, GGML_TYPE_F32 };
    if (window_ckpt) {
        int result = 0;
        try { window_ckpt_case(model, s44); }
        catch (const std::exception & e) { fprintf(stderr, "window checkpoint: FAIL: %s (%s)\n", e.what(), g_last_error.c_str()); result = 1; }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (mixed_swa) {
        int result = 0;
        try { mixed_swa_empty_case(model, s44); mixed_swa_slots_case(model, s44); mixed_swa_case(model, s44, tmp_dir); }
        catch (const std::exception & e) { fprintf(stderr, "mixed SWA: FAIL: %s (%s)\n", e.what(), g_last_error.c_str()); result = 1; }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (exact_sink) {
        int result = 0;
        try {
            exact_sink_case(model);
        } catch (const std::exception & e) {
            fprintf(stderr, "exact sink: FAIL: %s\n", e.what());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (lazy_swa || (argc > 1 && strcmp(argv[1], "--lazy-rows") == 0)) {
        int result = 0;
        try {
            lazy_rows_case(model, lazy_swa);
        } catch (const std::exception & e) {
            fprintf(stderr, "lazy rows: FAIL: %s (%s)\n", e.what(), g_last_error.c_str());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (compact) {
        int result = 0;
        try {
            compact_state_case(model, s44, tmp_dir);
        } catch (const std::exception & e) {
            fprintf(stderr, "compact state: FAIL: %s\n", e.what());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (argc > 1 && strcmp(argv[1], "--failed-restore-clear") == 0) {
        int result = 0;
        try {
            failed_restore_clear_case(model);
            printf("OK: failed-restore clear\n");
        } catch (const std::exception & e) {
            fprintf(stderr, "failed-restore clear: FAIL: %s\n", e.what());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (scratch_views) {
        int result = 0;
        try {
            scratch_views_case(model, s44);
            sj_cfg plain = s44;
            plain.plain = true;
            scratch_views_case(model, plain);
            printf("OK: empty future layers and unused cell suffixes preserve live bytes; multiple streams refuse borrowing\n");
        } catch (const std::exception & e) {
            fprintf(stderr, "scratch views: FAIL: %s\n", e.what());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (device_bytes) {
        int result = 0;
        try {
            device_bytes_case(model);
            printf("OK: packed TQ6/F16 sink device snapshot, reuse and clear, exact host bytes\n");
        } catch (const std::exception & e) {
            fprintf(stderr, "device bytes: FAIL: %s\n", e.what());
            result = 1;
        }
        llama_model_free(model);
        llama_backend_free();
        return result;
    }
    if (resident) {
        int fails = 0;
        try {
            for (uint32_t cells : { 768u, 1024u }) {
                sj_cfg c = s44;
                c.name = cells == 768 ? "4/4 resident768" : "4/4 resident1024";
                c.resident = cells;
                fails += run_case(model, c, {}, tmp_dir);
                fails += run_multi(model, c, false);
                fails += run_multi(model, c, true);
            }
            fails += run_multi_resident_4x(model, 768u, false);
            fails += run_multi_resident_4x(model, 1024u, true);
        } catch (const std::exception & e) {
            fprintf(stderr, "resident state: FAIL: %s\n", e.what());
            ++fails;
        }
        printf("%s: resident state round trips, single & multi-stream (2x/4x), GPU seals and continuation\n", fails ? "FAIL" : "OK");
        llama_model_free(model);
        llama_backend_free();
        return fails ? 1 : 0;
    }
    const sj_cfg s33  = { "3/3",        3, 3, GGML_TYPE_F32 };
    const sj_cfg s33t = { "3/3t",       3, 3, GGML_TYPE_I16 };
    const sj_cfg s32t = { "3/2t",       3, 2, GGML_TYPE_I16 };
    sj_cfg tier = s32t; tier.name = "3/2t+edge4/4"; tier.edge_layers = 1; tier.edge_body = GGML_TYPE_F32;
    sj_cfg q8   = s44; q8.name = "4/4 q8_0"; q8.staging = GGML_TYPE_Q8_0; q8.sink = GGML_TYPE_COUNT;
    sj_cfg q8_f16 = s44; q8_f16.name = "4/4 q8_0+f16sink"; q8_f16.staging = GGML_TYPE_Q8_0; q8_f16.sink = GGML_TYPE_F16;
    sj_cfg f16  = s33t; f16.name = "3/3t f16"; f16.staging = GGML_TYPE_F16; f16.sink = GGML_TYPE_COUNT;
    sj_cfg chunk = s33t; chunk.name = "3/3t chunk1"; chunk.flush_chunk = 1;
    sj_cfg fixed = s44; fixed.name = "4/4 fixed"; fixed.tail_max = 0;

    // config mismatches the 4/4 state must be refused by
    auto with = [](sj_cfg c, const char * name) { c.name = name; return c; };
    sj_cfg m_tail = with(s44, "tail 384");       m_tail.tail = 384;
    sj_cfg m_tmax = with(s44, "tail_max 1024");  m_tmax.tail_max = 1024;
    sj_cfg m_stg  = with(s44, "q8_0 staging");   m_stg.staging = GGML_TYPE_Q8_0; m_stg.sink = GGML_TYPE_COUNT;
    sj_cfg m_plain = with(s44, "plain f16");     m_plain.plain = true;

    const std::string wpath1 = write_transform(tmp_dir, "test-sjkvarn-state-w1.sjwu", 1);
    const std::string wpath2 = write_transform(tmp_dir, "test-sjkvarn-state-w2.sjwu", 2);
    sj_cfg w1 = s44; w1.name = "4/4 wush"; w1.transform = wpath1.c_str();
    sj_cfg w2 = with(s44, "other transform"); w2.transform = wpath2.c_str();
    sj_cfg w1t = s33t; w1t.name = "3/3t wush"; w1t.transform = wpath1.c_str();

    const std::vector<std::pair<sj_cfg, std::vector<sj_cfg>>> cases = {
        { s44,   { s33, s33t, s32t, tier, m_tail, m_tmax, m_stg, m_plain, w1 } },
        { w1,    { s44, w2 } },
        { w1t,   { s33t } },
        { s33,   { s44, s33t } },
        { s33t,  { s33, s32t, f16 } },
        { s32t,  { s33t, tier } },
        { tier,  { s32t } },
        { q8,    { s44, q8_f16 } },
        { q8_f16, { s44, q8 } },
        { f16,   { s33t } },
        { chunk, { s33t } },
        { fixed, { s44 } },
    };
    int fails = 0;
    int cases_run = 0;
    const bool multi_only = getenv("SJ_TEST_MULTI_ONLY") != nullptr; // debugging: only the multi-sequence checks
    for (const auto & c : cases) {
        if (multi_only) { break; }
        if (scalar_only && strcmp(c.first.name, s44.name) != 0 && strcmp(c.first.name, q8_f16.name) != 0) { continue; }
        if (getenv("SJ_TEST_CASE") && strcmp(getenv("SJ_TEST_CASE"), c.first.name) != 0) { continue; } // debugging
        ++cases_run;
        fails += run_case(model, c.first, c.second, tmp_dir);
    }
    if (!multi_only) {
        plain_mixed_control(model);
        ++cases_run;
        try {
            failed_restore_clear_case(model);
        } catch (const std::exception & e) {
            fprintf(stderr, "failed-restore clear: FAIL: %s\n", e.what());
            ++fails;
        }
    }
    int fails_multi = 0;
    int multi_run = 0;
    for (const auto & c : { s44, s33t, s32t }) {
        if (scalar_only && c.body != GGML_TYPE_F32) { continue; }
        ++multi_run;
        fails_multi += run_multi(model, c, false);
    }
    ++multi_run;
    fails_multi += run_multi(model, s44, true);
    if (!scalar_only) {
        ++multi_run;
        fails_multi += run_multi(model, w1t, false); // transform with one FA node per stream
    }
    int fails_mrope = 0;
    int mrope_run = 0;
    if (!multi_only) {
        llama_model * model_mrope = make_model(false, LLM_ARCH_QWEN2VL);
        if (!model_mrope) {
            fprintf(stderr, "M-RoPE model init failed\n");
            mrope_run = 1;
            fails_mrope = 1;
        } else {
            ++mrope_run;
            fails_mrope += run_mrope(model_mrope, s44, 100);
            if (!scalar_only || f16.body == GGML_TYPE_F32) {
                ++mrope_run;
                fails_mrope += run_mrope(model_mrope, f16, 200);
            }
            llama_model_free(model_mrope);
        }
    }
    printf("%s: %d/%d cases passed, multi-sequence %d/%d, M-RoPE %d/%d\n", fails || fails_multi || fails_mrope ? "FAIL" : "OK",
           cases_run - fails, cases_run, multi_run - fails_multi, multi_run, mrope_run - fails_mrope, mrope_run);
    fails += fails_multi + fails_mrope;
    llama_model_free(model);
    llama_backend_free();
    return fails ? 1 : 0;
}
