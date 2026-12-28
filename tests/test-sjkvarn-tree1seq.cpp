// TREE1SEQ N3: SJ-KVaRN 4/4 tree verify + compaction tests (CPU default, SJ_TEST_GPU=1 for CUDA).
//
// Builds a tiny 4-layer Llama model (head_dim=256, 2 KV heads, no external GGUF needed) and verifies:
//   1. tree1seq_unsupported() lifts single- and multi-stream SJ-KVaRN 4/4 scalar and keeps non-4/4, trellis,
//      tiered edge, INKREL (n_relative > 0), M-RoPE, and LSA (--check-lsa) refused.
//   2. Exact bit-for-bit compaction on every layer's K/V staging rows, F16 sink mirror rows (when inside
//      sink), untouched pre-tree sink/ring/body bytes, async CUDA sync before state serialization, and
//      exact SJ-KVaRN record bookkeeping (B, B_prev, N, draining, descriptor) vs independent chain verify.
//   3. End-to-end verify logits and post-commit continuation logits (across subsequent seals that seal
//      the compacted tree cells into 4-bit body records) vs independent chain verify across:
//      - inside F16 sink (staging + F16 sink mirror moves),
//      - open tail before first seal (TQ6_0 + F16 sink, Q8_0, F16 staging) + pre-tree tokens in batch,
//      - seal triggers during tree verify (fixed tail, adaptive tail, flush_chunk draining + rollback),
//      - ring wrap-around boundary with overlapping chained in-place moves (dst[m2] == src[m1]),
//      - F16 sink boundary straddle (cleanly declined for F16 sink; compacted bit-exact for Q8_0),
//      - declined split-ubatch tree with tail=0 (sealing during split and reopening on commit),
//      - 8 consecutive multi-round tree verify + compact steps.
//
// Usage:
//   test-sjkvarn-tree1seq                CPU tests (or GPU with SJ_TEST_GPU=1)
//   LLAMA_LSA_MODE=key test-sjkvarn-tree1seq --check-lsa

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-sjkvarn.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-cpp.h"

#include "gguf.h"

#include "../src/llama-kv-cache.h"
#include "../src/llama-context.h"
#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"
#include "test-kv-writer.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t N_VOCAB = 128;
static constexpr uint32_t N_LAYER = 4;

static bool use_gpu() {
    const char * e = getenv("SJ_TEST_GPU");
    return e != nullptr && atoi(e) != 0;
}

static void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

static void init_model_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen((uint32_t) std::hash<std::string>()(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.08f);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp((size_t) ggml_nelements(tensor));
    for (float & v : tmp) {
        v = dis(gen);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static llama_model * make_model(llm_arch arch = LLM_ARCH_LLAMA, uint32_t head_dim = 256, uint32_t n_relative = 0) {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(arch, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(arch));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  N_VOCAB);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(8192));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            2 * head_dim);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 N_LAYER);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(768));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        if (arch == LLM_ARCH_QWEN2VL) {
            const int32_t sections[4] = { 32, 48, 48, 0 };
            gguf_set_arr_data(meta, (std::string(llm_arch_name(arch)) + ".rope.dimension_sections").c_str(),
                    GGUF_TYPE_INT32, sections, 4);
        }
        std::vector<std::string> tokens(N_VOCAB);
        for (uint32_t i = 0; i < N_VOCAB; ++i) {
            tokens[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(N_VOCAB, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    if (use_gpu()) {
        mp.n_gpu_layers = 99;
    } else {
        mp.devices = no_devices;
    }
    llama_model * model = llama_model_init_from_user(meta, init_model_tensor, nullptr, mp);
    gguf_free(meta);
    require(model != nullptr, "llama_model_init_from_user failed");
    if (n_relative > 0) {
        model->hparams.n_relative = n_relative;
    }
    return model;
}

struct sj_cfg {
    const char * name;
    uint32_t  bits_k      = 4;
    uint32_t  bits_v      = 4;
    ggml_type body        = GGML_TYPE_F32;
    ggml_type staging     = GGML_TYPE_TQ6_0;
    ggml_type sink        = GGML_TYPE_F16; // F16 = separate fp16 sink, COUNT = inherit staging
    uint32_t  tail        = 256;
    uint32_t  tail_max    = 512;
    uint32_t  flush_chunk = 0;
    uint32_t  edge_layers = 0;
};

static llama_context * make_ctx(
        llama_model  * model,
        const sj_cfg & c,
        uint32_t       n_seq      = 1,
        uint32_t       n_ubatch   = 128,
        uint32_t       n_batch    = 128,
        uint32_t       n_ctx      = 4096,
        bool           kv_unified = false) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = n_ctx * n_seq;
    cp.kv_unified           = kv_unified;
    cp.n_batch              = n_batch;
    cp.n_ubatch             = n_ubatch;
    cp.n_threads            = 4;
    cp.n_threads_batch      = 4;
    cp.n_seq_max            = n_seq;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf              = true;
    cp.sj_kvarn_bits_k      = c.bits_k;
    cp.sj_kvarn_bits_v      = c.bits_v;
    cp.sj_kvarn_body_type   = c.body;
    cp.sj_kvarn_staging_type = c.staging;
    cp.sj_kvarn_sink_type   = c.sink;
    cp.sj_kvarn_sink        = 128;
    cp.sj_kvarn_tail        = c.tail;
    cp.sj_kvarn_tail_max    = c.tail_max;
    cp.sj_kvarn_flush_chunk = c.flush_chunk;
    cp.sj_kvarn_edge_layers = c.edge_layers;
    cp.sj_kvarn_edge_bits_k = 4;
    cp.sj_kvarn_edge_bits_v = 4;
    cp.sj_kvarn_edge_body_type = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, std::string("llama_init_from_model failed for ") + c.name);
    return ctx;
}

static llama_token token_at(llama_pos p, int salt) {
    return (llama_token) ((p * 37 + salt * 13 + 7) % (int) N_VOCAB);
}

static llama_kv_cache * cache_of(llama_context * ctx) {
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx));
    require(kv != nullptr, "expected llama_kv_cache");
    return kv;
}

static std::vector<int32_t> descriptor(llama_kv_cache * cache, llama_pos next_pos) {
    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    llama_ubatch ubatch = {};
    ubatch.pos = &next_pos;
    ubatch.n_seqs_unq = 1;
    ggml_tensor * desc = cache->build_input_sj_kvarn_desc(gctx, ubatch);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(gctx, ggml_backend_cpu_buffer_type());
    require(buffer != nullptr, "allocate descriptor");
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = sinfo.s1 = 0;
    sinfo.strm = { 0 };
    sinfo.idxs = { { (uint32_t) next_pos } };
    cache->set_input_sj_kvarn_desc(desc, &ubatch, sinfo);
    std::vector<int32_t> result(GGML_SJKVARN_DESC_N_ENTRIES);
    ggml_backend_tensor_get(desc, result.data(), 0, result.size() * sizeof(int32_t));
    ggml_backend_buffer_free(buffer);
    ggml_free(gctx);
    return result;
}

static std::vector<uint8_t> tget(const ggml_tensor * t, size_t off, size_t size) {
    std::vector<uint8_t> v(size);
    if (size > 0) {
        ggml_backend_tensor_get(t, v.data(), off, size);
    }
    return v;
}

struct live_snapshot {
    uint32_t B = 0;
    uint32_t N = 0;
    std::vector<int32_t> desc;
    std::vector<std::vector<uint8_t>> sink_k, sink_v, f16_k, f16_v, tail_k, tail_v, body;
};

static live_snapshot take_snapshot(llama_context * ctx, uint32_t limit_n = UINT32_MAX) {
    llama_synchronize(ctx);
    llama_kv_cache * kv = cache_of(ctx);
    live_snapshot s;
    s.B = kv->get_sj_kvarn_sealed_end(0);
    s.N = kv->get_sj_kvarn_visible_end();
    s.desc = descriptor(kv, (llama_pos) s.N);
    const uint32_t S   = (uint32_t) s.desc[GGML_SJKVARN_DESC_S];
    const uint32_t cap = (uint32_t) s.desc[GGML_SJKVARN_DESC_CAP];
    const uint32_t G   = (uint32_t) s.desc[GGML_SJKVARN_DESC_G];
    const uint32_t hkv = (uint32_t) s.desc[GGML_SJKVARN_DESC_HKV];
    const size_t rec_bytes = (size_t) s.desc[GGML_SJKVARN_DESC_RECBYTES];
    const bool f16_sink = s.desc[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;
    const uint32_t n_eff  = std::min(s.N, limit_n);
    const uint32_t n_sink = std::min(S, n_eff);
    const uint32_t n_rec  = s.B > S ? (s.B - S) / G : 0u;

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    llama_kv_cache::slot_info si;
    si.s0 = si.s1 = 0;
    si.strm = { 0 };
    si.idxs = { { 0 } };
    for (uint32_t il = 0; il < N_LAYER; ++il) {
        const ggml_tensor * k = kv->get_k(gctx, (int32_t) il, 0, si)->view_src;
        const ggml_tensor * v = kv->get_v(gctx, (int32_t) il, 0, si)->view_src;
        s.sink_k.push_back(tget(k, 0, (size_t) n_sink * k->nb[1]));
        s.sink_v.push_back(tget(v, 0, (size_t) n_sink * v->nb[1]));
        s.f16_k.push_back(f16_sink ? tget(k, (size_t) (S + cap) * k->nb[1], (size_t) n_sink * (size_t) k->ne[0] * 2) : std::vector<uint8_t>());
        s.f16_v.push_back(f16_sink ? tget(v, (size_t) (S + cap) * v->nb[1], (size_t) n_sink * (size_t) v->ne[0] * 2) : std::vector<uint8_t>());

        std::vector<uint8_t> tk, tv;
        for (uint32_t p = std::max(s.B, S); p < n_eff; ++p) {
            const uint32_t row = S + (p - S) % cap;
            auto rk = tget(k, (size_t) row * k->nb[1], k->nb[1]);
            auto rv = tget(v, (size_t) row * v->nb[1], v->nb[1]);
            tk.insert(tk.end(), rk.begin(), rk.end());
            tv.insert(tv.end(), rv.begin(), rv.end());
        }
        s.tail_k.push_back(std::move(tk));
        s.tail_v.push_back(std::move(tv));

        const ggml_tensor * body = kv->get_sj_kvarn_body((int32_t) il);
        s.body.push_back(tget(body, 0, (size_t) n_rec * (size_t) hkv * rec_bytes));
    }
    ggml_free(gctx);
    return s;
}

// Capture the exact staging (and optional F16 sink) rows at arbitrary cell indices for every layer.
struct cell_rows_snapshot {
    std::vector<std::vector<uint8_t>> k_rows, v_rows, f16_k_rows, f16_v_rows;
};

static cell_rows_snapshot capture_cells(llama_context * ctx, const std::vector<uint32_t> & cells, bool with_f16_sink) {
    llama_synchronize(ctx);
    llama_kv_cache * kv = cache_of(ctx);
    const auto d = descriptor(kv, 0);
    const uint32_t S   = (uint32_t) d[GGML_SJKVARN_DESC_S];
    const uint32_t cap = (uint32_t) d[GGML_SJKVARN_DESC_CAP];
    const bool f16_sink = with_f16_sink && d[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    llama_kv_cache::slot_info si;
    si.s0 = si.s1 = 0;
    si.strm = { 0 };
    si.idxs = { { 0 } };
    cell_rows_snapshot out;
    for (uint32_t il = 0; il < N_LAYER; ++il) {
        const ggml_tensor * k = kv->get_k(gctx, (int32_t) il, 0, si)->view_src;
        const ggml_tensor * v = kv->get_v(gctx, (int32_t) il, 0, si)->view_src;
        std::vector<uint8_t> kr, vr, fkr, fvr;
        for (uint32_t cell : cells) {
            const uint32_t row = cell < S ? cell : S + (cell - S) % cap;
            auto rk = tget(k, (size_t) row * k->nb[1], k->nb[1]);
            auto rv = tget(v, (size_t) row * v->nb[1], v->nb[1]);
            kr.insert(kr.end(), rk.begin(), rk.end());
            vr.insert(vr.end(), rv.begin(), rv.end());
            if (f16_sink) {
                require(cell < S, "capture_cells f16_sink cell >= S");
                const size_t f16_rb = (size_t) k->ne[0] * sizeof(ggml_fp16_t);
                auto fk = tget(k, (size_t) (S + cap) * k->nb[1] + (size_t) cell * f16_rb, f16_rb);
                auto fv = tget(v, (size_t) (S + cap) * v->nb[1] + (size_t) cell * f16_rb, f16_rb);
                fkr.insert(fkr.end(), fk.begin(), fk.end());
                fvr.insert(fvr.end(), fv.begin(), fv.end());
            }
        }
        out.k_rows.push_back(std::move(kr));
        out.v_rows.push_back(std::move(vr));
        out.f16_k_rows.push_back(std::move(fkr));
        out.f16_v_rows.push_back(std::move(fvr));
    }
    ggml_free(gctx);
    return out;
}

static void assert_same_bookkeeping(const live_snapshot & a, const live_snapshot & b, const std::string & tag) {
    require(a.B == b.B, tag + ": sealed end B mismatch (" + std::to_string(a.B) + " vs " + std::to_string(b.B) + ")");
    require(a.N == b.N, tag + ": visible end N mismatch (" + std::to_string(a.N) + " vs " + std::to_string(b.N) + ")");
    require(a.desc == b.desc, tag + ": SJ-KVaRN descriptor mismatch");
}

static void assert_same_snapshot(const live_snapshot & a, const live_snapshot & b, const std::string & tag) {
    assert_same_bookkeeping(a, b, tag);
    require(a.sink_k == b.sink_k && a.sink_v == b.sink_v, tag + ": sink staging bytes mismatch");
    require(a.f16_k == b.f16_k && a.f16_v == b.f16_v, tag + ": F16 sink bytes mismatch");
    require(a.tail_k == b.tail_k && a.tail_v == b.tail_v, tag + ": open tail ring rows mismatch");
    require(a.body == b.body, tag + ": sealed body records mismatch");
}

static std::vector<uint8_t> seq_state_nosync(llama_context * ctx) {
    // deliberately do not call llama_synchronize(ctx) first: tests tree1seq_async_sync() on CUDA
    const size_t n = llama_state_seq_get_size_ext(ctx, 0, 0);
    require(n > 0, "llama_state_seq_get_size_ext > 0");
    std::vector<uint8_t> buf(n);
    require(llama_state_seq_get_data_ext(ctx, buf.data(), n, 0, 0) == n, "llama_state_seq_get_data_ext");
    return buf;
}

static std::vector<float> decode_range(llama_context * ctx, llama_pos from, llama_pos to, int width, int salt = 0) {
    std::vector<float> last;
    for (llama_pos p = from; p < to;) {
        const int n = std::min<int>(width, (int) (to - p));
        llama_batch batch = llama_batch_init(n, 0, 1);
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j]     = token_at(p + j, salt);
            batch.pos[j]       = p + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = (j + 1 == n);
        }
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "decode_range failed at pos " + std::to_string(p));
        p += n;
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "logits missing");
        last.assign(logits, logits + N_VOCAB);
    }
    return last;
}

static void assert_close_logits(const std::vector<float> & a, const std::vector<float> & ref, float tol, const std::string & tag) {
    require(a.size() == ref.size(), tag + ": logits size mismatch");
    float max_ref = 0.0f;
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(ref[i]), tag + ": non-finite logit");
        max_ref  = std::max(max_ref, std::fabs(ref[i]));
        max_diff = std::max(max_diff, std::fabs(a[i] - ref[i]));
    }
    const float rel = max_diff / (1.0f + max_ref);
    require(rel <= tol, tag + ": logit diff " + std::to_string(rel) + " > tol " + std::to_string(tol));
}

static std::vector<int32_t> compute_depths(const std::vector<int32_t> & parent) {
    std::vector<int32_t> depth(parent.size(), 0);
    for (size_t c = 1; c < parent.size(); ++c) {
        depth[c] = depth[(size_t) parent[c]] + 1;
    }
    return depth;
}

static void test_unsupported_matrix(llama_model * model) {
    // 1. Supported single-stream SJ-KVaRN 4/4 scalar variants
    const sj_cfg ok_cfgs[] = {
        { "4/4 TQ6+F16sink", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16,   256, 512, 0, 0 },
        { "4/4 TQ6+TQ6sink", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_COUNT, 256, 512, 0, 0 },
        { "4/4 Q8_0",        4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0,  GGML_TYPE_COUNT, 256, 512, 0, 0 },
        { "4/4 F16",         4, 4, GGML_TYPE_F32, GGML_TYPE_F16,   GGML_TYPE_COUNT, 256, 512, 0, 0 },
    };
    const int32_t tiny_par[3] = { -1, 0, 0 };
    for (const auto & c : ok_cfgs) {
        llama_context * ctx = make_ctx(model, c);
        const char * why = llama_tree1seq_unsupported(ctx);
        require(why == nullptr, std::string("expected supported for ") + c.name + ", got: " + (why ? why : ""));
        require(llama_tree1seq_set(ctx, 0, tiny_par, 3), std::string("tree1seq_set failed for ") + c.name);
        require(!llama_tree1seq_set(ctx, 0, nullptr, 0), "disarm should return false");
        llama_free(ctx);
    }

    // 2. Refused SJ-KVaRN variants
    const sj_cfg bad_cfgs[] = {
        { "3/3 scalar",      3, 3, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 },
        { "4/4 trellis",     4, 4, GGML_TYPE_I16, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 },
        { "3/3 trellis",     3, 3, GGML_TYPE_I16, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 },
        { "4/4 edge tier",   4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 1 },
    };
    for (const auto & c : bad_cfgs) {
        llama_context * ctx = make_ctx(model, c);
        require(llama_tree1seq_unsupported(ctx) != nullptr, std::string("expected refusal for ") + c.name);
        require(!llama_tree1seq_set(ctx, 0, tiny_par, 3), std::string("expected arm refusal for ") + c.name);
        llama_free(ctx);
    }

    // 3. Multi-stream SJ-KVaRN 4/4 (2u & 4u, separate & unified pool) must be supported
    for (uint32_t ns : { 2u, 4u }) {
        for (bool uni : { false, true }) {
            llama_context * ctx = make_ctx(model, ok_cfgs[0], ns, 128, 128, 2048, uni);
            const char * why = llama_tree1seq_unsupported(ctx);
            require(why == nullptr, std::string("multi-stream SJ-KVaRN expected supported (n_seq=") +
                    std::to_string(ns) + ", unified=" + std::to_string(uni) + "), got: " + (why ? why : ""));
            for (llama_seq_id s = 0; s < (llama_seq_id) ns; ++s) {
                require(llama_tree1seq_set(ctx, s, tiny_par, 3), "multi-stream arm failed");
                require(!llama_tree1seq_set(ctx, s, nullptr, 0), "multi-stream disarm should return false");
            }
            llama_free(ctx);
        }
    }

    // 4. INKREL (n_relative > 0) must stay refused
    {
        llama_model * m_rel = make_model(LLM_ARCH_LLAMA, 256, /*n_relative=*/ 16);
        llama_context * ctx = make_ctx(m_rel, ok_cfgs[0]);
        const char * why = llama_tree1seq_unsupported(ctx);
        require(why != nullptr && strstr(why, "INKREL") != nullptr, "INKREL must be refused");
        require(!llama_tree1seq_set(ctx, 0, tiny_par, 3), "INKREL arm must fail");
        llama_free(ctx);
        llama_model_free(m_rel);
    }

    // 5. M-RoPE model (text-only, no projector) is allowed on SJ-KVaRN (server refuses projector; find_slot refuses image cols)
    {
        llama_model * m_vl = make_model(LLM_ARCH_QWEN2VL, 256, 0);
        llama_context * ctx = make_ctx(m_vl, ok_cfgs[0]);
        require(llama_tree1seq_unsupported(ctx) == nullptr, "M-RoPE text-only SJ-KVaRN should be allowed");
        require(llama_tree1seq_set(ctx, 0, tiny_par, 3), "M-RoPE text-only SJ-KVaRN arm must succeed");
        llama_tree1seq_set(ctx, 0, nullptr, 0);
        llama_free(ctx);
        llama_model_free(m_vl);
    }

    printf("  [PASS] unsupported matrix (multi-stream + M-RoPE text-only allowed; non-4/4, trellis, tiered, INKREL refused)\n");
}

static void test_flag_off_unarmed(llama_model * model) {
    const sj_cfg cfg = { "4/4 unarmed", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 };
    llama_context * a = make_ctx(model, cfg);
    llama_context * b = make_ctx(model, cfg);
    const auto la = decode_range(a, 0, 300, 64, 3);
    const auto lb = decode_range(b, 0, 300, 64, 3);
    const int32_t root[1] = { 0 };
    require(!llama_tree1seq_commit(a, 0, root, 1), "unarmed commit must return false");
    assert_close_logits(la, lb, 0.0f, "unarmed parity");
    assert_same_snapshot(take_snapshot(a), take_snapshot(b), "unarmed snapshot");
    llama_free(a);
    llama_free(b);
    printf("  [PASS] flag-off / unarmed parity\n");
}

static void compare_tree_vs_chain(
        llama_model                * model,
        const sj_cfg               & cfg,
        const std::string          & tag,
        llama_pos                    prefix_len,
        int32_t                      pre_len,
        const std::vector<int32_t> & parent,
        const std::vector<int32_t> & accept_path,
        int32_t                      post_len,
        uint32_t                     n_ubatch = 128,
        uint32_t                     n_batch  = 128,
        float                        override_tol = -1.0f) {
    const int32_t n_cols = (int32_t) parent.size();
    const int32_t n_acc  = (int32_t) accept_path.size();
    const auto depth = compute_depths(parent);
    const float verify_tol = override_tol > 0.0f ? override_tol : (use_gpu() ? 2e-3f : 2e-4f);
    const float cont_tol   = override_tol > 0.0f ? override_tol : (use_gpu() ? 2e-3f : 2e-4f);

    std::vector<llama_token> tree_toks((size_t) n_cols);
    for (int32_t c = 0; c < n_cols; ++c) {
        tree_toks[(size_t) c] = token_at(prefix_len + pre_len + c, 19 + c);
    }

    llama_context * ctx_tree = make_ctx(model, cfg, 1, n_ubatch, n_batch);
    llama_context * ctx_ref  = make_ctx(model, cfg, 1, n_ubatch, n_batch);

    if (prefix_len > 0) {
        decode_range(ctx_tree, 0, prefix_len, (int) std::min<uint32_t>(n_ubatch, 128u), 5);
        decode_range(ctx_ref,  0, prefix_len, (int) std::min<uint32_t>(n_ubatch, 128u), 5);
    }

    const uint32_t cell0 = (uint32_t) (prefix_len + pre_len);
    const bool inside_sink = cell0 + (uint32_t) n_cols <= 128u;

    // Tree verify on ctx_tree
    require(llama_tree1seq_set(ctx_tree, 0, parent.data(), n_cols), tag + ": tree1seq_set");
    std::vector<std::vector<float>> tree_logits((size_t) n_acc);
    {
        const int32_t total = pre_len + n_cols;
        llama_batch b = llama_batch_init(total, 0, 1);
        b.n_tokens = total;
        for (int32_t j = 0; j < pre_len; ++j) {
            b.token[j]     = token_at(prefix_len + j, 29);
            b.pos[j]       = prefix_len + j;
            b.n_seq_id[j]  = 1;
            b.seq_id[j][0] = 0;
            b.logits[j]    = false;
        }
        const llama_pos pos0 = prefix_len + pre_len;
        for (int32_t c = 0; c < n_cols; ++c) {
            const int32_t row = pre_len + c;
            b.token[row]     = tree_toks[(size_t) c];
            b.pos[row]       = pos0 + depth[(size_t) c];
            b.n_seq_id[row]  = 1;
            b.seq_id[row][0] = 0;
            b.logits[row]    = true;
        }
        const int rc = llama_decode(ctx_tree, b);
        require(rc == 0, tag + ": tree llama_decode failed (" + std::to_string(rc) + ")");
        require(llama_tree1seq_declined(ctx_tree, 0) == nullptr,
                tag + ": unexpected decline: " + (llama_tree1seq_declined(ctx_tree, 0) ? llama_tree1seq_declined(ctx_tree, 0) : ""));
        for (int32_t d = 0; d < n_acc; ++d) {
            const float * l = llama_get_logits_ith(ctx_tree, pre_len + accept_path[(size_t) d]);
            require(l != nullptr, tag + ": missing tree logits");
            tree_logits[(size_t) d].assign(l, l + N_VOCAB);
        }
        llama_batch_free(b);
    }

    // Capture the exact pre-commit K/V rows of the accepted columns BEFORE commit
    std::vector<uint32_t> src_cells((size_t) n_acc), dst_cells((size_t) n_acc);
    for (int32_t d = 0; d < n_acc; ++d) {
        src_cells[(size_t) d] = cell0 + (uint32_t) accept_path[(size_t) d];
        dst_cells[(size_t) d] = cell0 + (uint32_t) d;
    }
    const auto pre_commit_accepted = capture_cells(ctx_tree, src_cells, inside_sink);

    // Compact accepted path on ctx_tree
    require(llama_tree1seq_commit(ctx_tree, 0, accept_path.data(), n_acc), tag + ": tree1seq_commit failed");

    // Test immediate state save WITHOUT explicit llama_synchronize (proves tree1seq_async_sync() works on CUDA)
    const auto st_nosync = seq_state_nosync(ctx_tree);
    llama_synchronize(ctx_tree);
    const auto st_synced = seq_state_nosync(ctx_tree);
    require(st_nosync == st_synced, tag + ": async compaction raced with state_seq_get_data");

    // Verify compacted depth cells match pre-commit accepted-column rows BIT FOR BIT
    const auto post_commit_depths = capture_cells(ctx_tree, dst_cells, inside_sink);
    require(post_commit_depths.k_rows == pre_commit_accepted.k_rows &&
            post_commit_depths.v_rows == pre_commit_accepted.v_rows,
            tag + ": compacted staging K/V rows do not match pre-commit accepted columns bit-for-bit");
    require(post_commit_depths.f16_k_rows == pre_commit_accepted.f16_k_rows &&
            post_commit_depths.f16_v_rows == pre_commit_accepted.f16_v_rows,
            tag + ": compacted F16 sink K/V rows do not match pre-commit accepted columns bit-for-bit");

    // Reference chain verify of exact accepted path on ctx_ref
    std::vector<std::vector<float>> ref_logits((size_t) n_acc);
    {
        const int32_t total = pre_len + n_acc;
        llama_batch b = llama_batch_init(total, 0, 1);
        b.n_tokens = total;
        for (int32_t j = 0; j < pre_len; ++j) {
            b.token[j]     = token_at(prefix_len + j, 29);
            b.pos[j]       = prefix_len + j;
            b.n_seq_id[j]  = 1;
            b.seq_id[j][0] = 0;
            b.logits[j]    = false;
        }
        const llama_pos pos0 = prefix_len + pre_len;
        for (int32_t d = 0; d < n_acc; ++d) {
            const int32_t row = pre_len + d;
            b.token[row]     = tree_toks[(size_t) accept_path[(size_t) d]];
            b.pos[row]       = pos0 + d;
            b.n_seq_id[row]  = 1;
            b.seq_id[row][0] = 0;
            b.logits[row]    = true;
        }
        const int rc = llama_decode(ctx_ref, b);
        require(rc == 0, tag + ": chain llama_decode failed");
        for (int32_t d = 0; d < n_acc; ++d) {
            const float * l = llama_get_logits_ith(ctx_ref, pre_len + d);
            require(l != nullptr, tag + ": missing chain logits");
            ref_logits[(size_t) d].assign(l, l + N_VOCAB);
        }
        llama_batch_free(b);
    }

    // 1. Verify logits along accepted path match independent chain verify
    for (int32_t d = 0; d < n_acc; ++d) {
        assert_close_logits(tree_logits[(size_t) d], ref_logits[(size_t) d], verify_tol,
                tag + " verify depth " + std::to_string(d));
    }

    // 2. Bookkeeping (B, B_prev, N, draining, descriptor) and all pre-tree rows & sealed records match BIT FOR BIT
    const llama_pos expected_end = prefix_len + pre_len + n_acc;
    require(llama_memory_seq_pos_min(llama_get_memory(ctx_tree), 0) == 0, tag + ": pos_min");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx_tree), 0) == expected_end - 1, tag + ": pos_max");
    const auto snap_pre_tree = take_snapshot(ctx_tree, (uint32_t) prefix_len);
    const auto snap_pre_ref  = take_snapshot(ctx_ref,  (uint32_t) prefix_len);
    assert_same_snapshot(snap_pre_tree, snap_pre_ref, tag + " pre-tree & sealed records");

    // When batch sizes match (pure-chain tree with n_cols == n_acc), even the tree rows & full state are bit-exact
    if (n_cols == n_acc) {
        assert_same_snapshot(take_snapshot(ctx_tree), take_snapshot(ctx_ref), tag + " exact-size full snapshot");
        require(st_nosync == seq_state_nosync(ctx_ref), tag + " exact-size serialized state");
    }

    // 3. Continue both contexts past further seals (sealing the compacted tree cells into 4-bit body records)
    if (post_len > 0) {
        const int32_t single_steps = std::min<int32_t>(4, post_len);
        for (int32_t s = 0; s < single_steps; ++s) {
            const auto lt = decode_range(ctx_tree, expected_end + s, expected_end + s + 1, 1, 41);
            const auto lr = decode_range(ctx_ref,  expected_end + s, expected_end + s + 1, 1, 41);
            assert_close_logits(lt, lr, cont_tol, tag + " step+" + std::to_string(s));
        }
        if (post_len > single_steps) {
            const auto lt = decode_range(ctx_tree, expected_end + single_steps, expected_end + post_len, 64, 41);
            const auto lr = decode_range(ctx_ref,  expected_end + single_steps, expected_end + post_len, 64, 41);
            assert_close_logits(lt, lr, cont_tol, tag + " post-seal continuation");
        }
        assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), tag + " post-continuation bookkeeping");
        if (n_cols == n_acc) {
            assert_same_snapshot(take_snapshot(ctx_tree), take_snapshot(ctx_ref), tag + " exact-size post-continuation");
        }
    }

    llama_free(ctx_tree);
    llama_free(ctx_ref);
}

static void test_regimes(llama_model * model) {
    // Overlapping chained-move tree: path {0, 2, 3, 4} moves 2->1, then 3->2 (overwriting old 2), then 4->3 (overwriting old 3)
    const std::vector<int32_t> par_chain_hazard = { -1, 0, 0, 2, 3, 2, 5 };
    // Multi-branch 9-column tree (chain 0..3, deep branch 0->4->5->6, mid branch 0->1->7, side branch 0->4->8)
    const std::vector<int32_t> par_wide = { -1, 0, 1, 2, 0, 4, 5, 1, 4 };
    // Pure chain of length 4 (n_cols == n_acc -> full byte-for-byte state match vs chain decode)
    const std::vector<int32_t> par_pure_chain = { -1, 0, 1, 2 };

    const sj_cfg cfg_tq6 = { "TQ6+F16sink", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16,   256, 512, 0, 0 };
    const sj_cfg cfg_q8  = { "Q8_0",        4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0,  GGML_TYPE_COUNT, 256, 512, 0, 0 };
    const sj_cfg cfg_f16 = { "F16",         4, 4, GGML_TYPE_F32, GGML_TYPE_F16,   GGML_TYPE_COUNT, 256, 512, 0, 0 };

    // Regime A: inside F16 sink (cell0 + n_cols <= 128) -- moves both staging and F16 sink mirror
    compare_tree_vs_chain(model, cfg_tq6, "sink_overlap",    20, 0, par_chain_hazard, { 0, 2, 3, 4 }, 160);
    compare_tree_vs_chain(model, cfg_tq6, "sink_root",       20, 0, par_wide,         { 0 },          160);
    compare_tree_vs_chain(model, cfg_tq6, "sink_pure_chain", 20, 0, par_pure_chain,   { 0, 1, 2, 3 }, 160);
    printf("  [PASS] Regime A: inside F16 sink (overlap, root, pure chain)\n");

    // Regime B: open tail before first seal across TQ6_0, Q8_0, F16 staging + pre-tree rows in batch
    compare_tree_vs_chain(model, cfg_tq6, "tail_tq6_deep", 200, 0, par_wide,         { 0, 4, 5, 6 }, 260);
    compare_tree_vs_chain(model, cfg_tq6, "tail_tq6_mid",  200, 0, par_wide,         { 0, 1, 7 },    260);
    compare_tree_vs_chain(model, cfg_tq6, "tail_pre5_ovl", 200, 5, par_chain_hazard, { 0, 2, 3, 4 }, 260);
    compare_tree_vs_chain(model, cfg_q8,  "tail_q8_ovl",   200, 0, par_chain_hazard, { 0, 2, 3, 4 }, 260);
    compare_tree_vs_chain(model, cfg_f16, "tail_f16_deep", 200, 0, par_wide,         { 0, 4, 5, 6 }, 260);
    printf("  [PASS] Regime B: open tail (TQ6_0, Q8_0, F16 staging, pre-tree rows)\n");

    // Regime C: seal triggers during tree verify (fixed tail, adaptive tail, flush_chunk draining, and flush_chunk rollback)
    const sj_cfg cfg_fixed = { "fixed_tail",  4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256,   0, 0, 0 };
    const sj_cfg cfg_chunk = { "flush_chunk", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 128, 384, 1, 0 };
    compare_tree_vs_chain(model, cfg_fixed, "seal_fixed_384",  384, 0,   par_chain_hazard, { 0, 2, 3, 4 }, 260);
    compare_tree_vs_chain(model, cfg_tq6,   "seal_adapt_640",  640, 0,   par_wide,         { 0, 4, 5, 6 }, 260);
    compare_tree_vs_chain(model, cfg_chunk, "seal_chunk_dec",  512, 0,   par_chain_hazard, { 0, 2, 3 },    260);
    // flush_chunk rollback corner case: pre_len=123 + n_cols=7 => nt_tree=130 >= 128 (full flush B=384, draining=0)
    // vs pre_len=123 + n_acc=3 => nt_chain=126 < 128 (chunk flush B=256, draining=1); commit rolls B back to 256
    // (wider logit tol because tree verify attended [256, 384) as 4-bit while chain attended it as TQ6)
    compare_tree_vs_chain(model, cfg_chunk, "seal_chunk_roll", 512, 123, par_chain_hazard, { 0, 2, 3 },    260, 256, 256, 5e-2f);
    printf("  [PASS] Regime C: seal boundaries (fixed, adaptive, flush_chunk drain + rollback)\n");

    // Regime D: ring wrap-around boundary (tree straddles S + cap - 1 -> S)
    uint32_t cap = 0;
    {
        llama_context * probe = make_ctx(model, cfg_tq6, 1, 128, 128);
        cap = cache_of(probe)->get_sj_kvarn_capacity();
        llama_free(probe);
    }
    require(cap >= 256, "unexpected ring cap");
    const llama_pos wrap_prefix = (llama_pos) (128u + cap - 3u);
    compare_tree_vs_chain(model, cfg_tq6, "ring_wrap_ovl",  wrap_prefix, 0, par_chain_hazard, { 0, 2, 3, 4 }, 260);
    compare_tree_vs_chain(model, cfg_tq6, "ring_wrap_deep", wrap_prefix, 0, par_wide,         { 0, 4, 5, 6 }, 260);
    printf("  [PASS] Regime D: ring wrap-around boundary (cap=%u, cell0=%d)\n", cap, (int) wrap_prefix);
}

static void test_sink_straddle(llama_model * model) {
    const std::vector<int32_t> par = { -1, 0, 1, 2, 0, 4 };
    const auto depth = compute_depths(par);
    const int32_t n_cols = (int32_t) par.size();
    const llama_pos p0 = 125; // cells 125..130 straddle S=128
    const float tol = use_gpu() ? 2e-3f : 2e-4f;

    // 1. TQ6_0 + F16 sink: straddling S=128 must cleanly decline; chain commit exact, branch refused
    const sj_cfg cfg_f16sink = { "TQ6+F16sink", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 };
    for (int mode = 0; mode < 2; ++mode) {
        // mode 0: accept chain prefix {0, 1, 2}; mode 1: try branch {0, 4, 5} (must return false and keep root {0})
        llama_context * ctx_tree = make_ctx(model, cfg_f16sink);
        llama_context * ctx_ref  = make_ctx(model, cfg_f16sink);
        decode_range(ctx_tree, 0, p0, 128, 7);
        decode_range(ctx_ref,  0, p0, 128, 7);

        require(llama_tree1seq_set(ctx_tree, 0, par.data(), n_cols), "straddle arm");
        llama_batch bt = llama_batch_init(n_cols, 0, 1);
        bt.n_tokens = n_cols;
        for (int32_t c = 0; c < n_cols; ++c) {
            bt.token[c]     = token_at(p0 + c, 61);
            bt.pos[c]       = p0 + depth[(size_t) c];
            bt.n_seq_id[c]  = 1;
            bt.seq_id[c][0] = 0;
            bt.logits[c]    = true;
        }
        require(llama_decode(ctx_tree, bt) == 0, "straddle decode");
        const char * dec = llama_tree1seq_declined(ctx_tree, 0);
        require(dec != nullptr && strstr(dec, "F16 sink") != nullptr, "expected F16 sink straddle decline");

        std::vector<float> chain2_tree(llama_get_logits_ith(ctx_tree, 2), llama_get_logits_ith(ctx_tree, 2) + N_VOCAB);
        llama_batch_free(bt);

        if (mode == 0) {
            const int32_t path[3] = { 0, 1, 2 };
            require(llama_tree1seq_commit(ctx_tree, 0, path, 3), "straddle chain commit should succeed");

            llama_batch br = llama_batch_init(3, 0, 1);
            br.n_tokens = 3;
            for (int32_t d = 0; d < 3; ++d) {
                br.token[d] = token_at(p0 + d, 61);
                br.pos[d] = p0 + d;
                br.n_seq_id[d] = 1;
                br.seq_id[d][0] = 0;
                br.logits[d] = (d == 2);
            }
            require(llama_decode(ctx_ref, br) == 0, "straddle ref decode");
            std::vector<float> chain2_ref(llama_get_logits_ith(ctx_ref, 2), llama_get_logits_ith(ctx_ref, 2) + N_VOCAB);
            llama_batch_free(br);

            assert_close_logits(chain2_tree, chain2_ref, tol, "straddle chain logit");
            assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "straddle chain bookkeeping");
            const auto lt = decode_range(ctx_tree, p0 + 3, p0 + 180, 64, 71);
            const auto lr = decode_range(ctx_ref,  p0 + 3, p0 + 180, 64, 71);
            assert_close_logits(lt, lr, tol, "straddle chain continuation");
            assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "straddle chain post-cont");
        } else {
            const int32_t branch[3] = { 0, 4, 5 };
            require(!llama_tree1seq_commit(ctx_tree, 0, branch, 3), "straddle branch commit must return false");

            llama_batch br = llama_batch_init(1, 0, 1);
            br.n_tokens = 1;
            br.token[0] = token_at(p0, 61);
            br.pos[0] = p0;
            br.n_seq_id[0] = 1;
            br.seq_id[0][0] = 0;
            br.logits[0] = true;
            require(llama_decode(ctx_ref, br) == 0, "straddle root ref decode");
            llama_batch_free(br);

            assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "straddle branch rollback bookkeeping");
            const auto lt = decode_range(ctx_tree, p0 + 1, p0 + 180, 64, 73);
            const auto lr = decode_range(ctx_ref,  p0 + 1, p0 + 180, 64, 73);
            assert_close_logits(lt, lr, tol, "straddle branch rollback continuation");
            assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "straddle branch rollback post-cont");
        }
        llama_free(ctx_tree);
        llama_free(ctx_ref);
    }

    // 2. Q8_0 staging (no separate F16 sink): straddling S=128 MUST NOT decline and compacts bit-identically
    const sj_cfg cfg_q8 = { "Q8_0_straddle", 4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_COUNT, 256, 512, 0, 0 };
    compare_tree_vs_chain(model, cfg_q8, "q8_straddle_branch", p0, 0, par, { 0, 4, 5 }, 200);
    printf("  [PASS] Regime E: sink boundary straddle (F16-sink decline + Q8_0 compaction)\n");
}

static void test_declined_split_ubatch(llama_model * model) {
    // n_ubatch = 4 < n_cols = 6 with tail = 0: split ubatch 2 starts at cell 258 and seals [128, 256).
    const sj_cfg cfg_t0 = { "split_tail0", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 0, 0, 0, 0 };
    const std::vector<int32_t> par = { -1, 0, 1, 2, 0, 4 };
    const auto depth = compute_depths(par);
    const int32_t n_cols = (int32_t) par.size();
    const llama_pos p0 = 254; // u0: 254..257, u1: 258..259 -> seals [128, 256)
    const float tol = use_gpu() ? 2e-3f : 2e-4f;

    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: root {0} (new_end=255 < B=256 -> reopens B to 128)
        // mode 1: branch {0, 4, 5} (declined -> returns false, new_end=255 < B=256 -> reopens B to 128)
        // mode 2: chain {0, 1, 2} (new_end=257 >= B=256 -> keeps sealed [128, 256))
        llama_context * ctx_tree = make_ctx(model, cfg_t0, 1, /*n_ubatch=*/ 4, /*n_batch=*/ 64);
        llama_context * ctx_ref  = make_ctx(model, cfg_t0, 1, /*n_ubatch=*/ 4, /*n_batch=*/ 64);
        decode_range(ctx_tree, 0, p0, 4, 11);
        decode_range(ctx_ref,  0, p0, 4, 11);

        require(llama_tree1seq_set(ctx_tree, 0, par.data(), n_cols), "split arm");
        llama_batch bt = llama_batch_init(n_cols, 0, 1);
        bt.n_tokens = n_cols;
        for (int32_t c = 0; c < n_cols; ++c) {
            bt.token[c]     = token_at(p0 + c, 83);
            bt.pos[c]       = p0 + depth[(size_t) c];
            bt.n_seq_id[c]  = 1;
            bt.seq_id[c][0] = 0;
            bt.logits[c]    = true;
        }
        require(llama_decode(ctx_tree, bt) == 0, "split decode");
        llama_batch_free(bt);
        require(llama_tree1seq_declined(ctx_tree, 0) != nullptr, "split tree must be declined");
        require(cache_of(ctx_tree)->get_sj_kvarn_sealed_end(0) == 256u, "split u1 should have sealed [128, 256)");

        int32_t keep = 1;
        if (mode == 0) {
            const int32_t path[1] = { 0 };
            require(llama_tree1seq_commit(ctx_tree, 0, path, 1), "split root commit");
            require(cache_of(ctx_tree)->get_sj_kvarn_sealed_end(0) == 128u, "split root must reopen B to 128");
            keep = 1;
        } else if (mode == 1) {
            const int32_t branch[3] = { 0, 4, 5 };
            require(!llama_tree1seq_commit(ctx_tree, 0, branch, 3), "split branch commit must return false");
            require(cache_of(ctx_tree)->get_sj_kvarn_sealed_end(0) == 128u, "split branch rollback must reopen B to 128");
            keep = 1;
        } else {
            const int32_t path[3] = { 0, 1, 2 };
            require(llama_tree1seq_commit(ctx_tree, 0, path, 3), "split chain commit");
            keep = 3;
        }

        // Decode matching accepted chain on ref (using same n_ubatch=4)
        {
            llama_batch br = llama_batch_init(keep, 0, 1);
            br.n_tokens = keep;
            for (int32_t d = 0; d < keep; ++d) {
                br.token[d]     = token_at(p0 + d, 83);
                br.pos[d]       = p0 + d;
                br.n_seq_id[d]  = 1;
                br.seq_id[d][0] = 0;
                br.logits[d]    = (d + 1 == keep);
            }
            require(llama_decode(ctx_ref, br) == 0, "split ref decode");
            llama_batch_free(br);
        }

        // Continue both past cell 390 so group [128, 256) and [256, 384) are both sealed on both contexts
        const auto lt = decode_range(ctx_tree, p0 + keep, 392, 4, 97);
        const auto lr = decode_range(ctx_ref,  p0 + keep, 392, 4, 97);
        assert_close_logits(lt, lr, tol, "split mode " + std::to_string(mode) + " continuation");
        assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "split mode " + std::to_string(mode) + " post-seal");

        llama_free(ctx_tree);
        llama_free(ctx_ref);
    }

    printf("  [PASS] Regime F: declined split-ubatch with tail=0 seal & reopen\n");
}

static void test_multi_round(llama_model * model) {
    const sj_cfg cfg = { "multi_round", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 128, 256, 0, 0 };
    llama_context * ctx_tree = make_ctx(model, cfg, 1, 128, 128);
    llama_context * ctx_ref  = make_ctx(model, cfg, 1, 128, 128);

    const std::vector<int32_t> par = { -1, 0, 0, 2, 3, 2, 5, 1 };
    const auto depth = compute_depths(par);
    const std::vector<std::vector<int32_t>> paths = {
        { 0, 2, 3, 4 },
        { 0, 1, 7 },
        { 0 },
        { 0, 2, 5, 6 },
        { 0, 1 },
        { 0, 2, 3, 4 },
        { 0, 2, 5 },
        { 0, 1, 7 },
    };

    llama_pos pos = 360;
    decode_range(ctx_tree, 0, pos, 128, 5);
    decode_range(ctx_ref,  0, pos, 128, 5);

    const float tol = use_gpu() ? 3e-3f : 3e-4f;
    for (size_t r = 0; r < paths.size(); ++r) {
        const auto & accept = paths[r];
        const int32_t n_cols = (int32_t) par.size();
        const int32_t n_acc  = (int32_t) accept.size();
        std::vector<llama_token> toks((size_t) n_cols);
        for (int32_t c = 0; c < n_cols; ++c) {
            toks[(size_t) c] = token_at(pos + c, 100 + (int) r * 7 + c);
        }

        require(llama_tree1seq_set(ctx_tree, 0, par.data(), n_cols), "multi-round arm");
        llama_batch bt = llama_batch_init(n_cols, 0, 1);
        bt.n_tokens = n_cols;
        for (int32_t c = 0; c < n_cols; ++c) {
            bt.token[c]     = toks[(size_t) c];
            bt.pos[c]       = pos + depth[(size_t) c];
            bt.n_seq_id[c]  = 1;
            bt.seq_id[c][0] = 0;
            bt.logits[c]    = true;
        }
        require(llama_decode(ctx_tree, bt) == 0, "multi-round tree decode");
        llama_batch_free(bt);
        require(llama_tree1seq_declined(ctx_tree, 0) == nullptr, "multi-round unexpected decline");

        std::vector<uint32_t> src_cells((size_t) n_acc), dst_cells((size_t) n_acc);
        for (int32_t d = 0; d < n_acc; ++d) {
            src_cells[(size_t) d] = (uint32_t) pos + (uint32_t) accept[(size_t) d];
            dst_cells[(size_t) d] = (uint32_t) pos + (uint32_t) d;
        }
        const auto pre_rows = capture_cells(ctx_tree, src_cells, false);
        require(llama_tree1seq_commit(ctx_tree, 0, accept.data(), n_acc), "multi-round commit");
        const auto post_rows = capture_cells(ctx_tree, dst_cells, false);
        require(post_rows.k_rows == pre_rows.k_rows && post_rows.v_rows == pre_rows.v_rows,
                "multi-round " + std::to_string(r) + " compacted rows bit-exact");

        llama_batch br = llama_batch_init(n_acc, 0, 1);
        br.n_tokens = n_acc;
        for (int32_t d = 0; d < n_acc; ++d) {
            br.token[d]     = toks[(size_t) accept[(size_t) d]];
            br.pos[d]       = pos + d;
            br.n_seq_id[d]  = 1;
            br.seq_id[d][0] = 0;
            br.logits[d]    = true;
        }
        require(llama_decode(ctx_ref, br) == 0, "multi-round ref decode");
        llama_batch_free(br);

        pos += n_acc;
        // interleave 32 regular tokens between rounds to cross multiple seals and wrap points
        const auto lt = decode_range(ctx_tree, pos, pos + 32, 32, 200 + (int) r);
        const auto lr = decode_range(ctx_ref,  pos, pos + 32, 32, 200 + (int) r);
        pos += 32;
        assert_close_logits(lt, lr, tol, "multi-round " + std::to_string(r));
        assert_same_bookkeeping(take_snapshot(ctx_tree), take_snapshot(ctx_ref), "multi-round " + std::to_string(r));
    }

    llama_free(ctx_tree);
    llama_free(ctx_ref);
    printf("  [PASS] Regime G: 8 consecutive tree verify + compact rounds\n");
}

static void test_ahead_stage_and_seq_rm(llama_model * model) {
    // Regime H: fixed-tail SJ-KVaRN (tail_max == 0, Nano default) + suffix seq_rm() st.N sync
    // + ahead_can_stage() / ahead_commit_rows() across a seal boundary.
    {
        const sj_cfg cfg = { "4/4 fixed-tail ahead", 4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_COUNT, 256, 0, 0, 0 };
        llama_context * ctx = make_ctx(model, cfg, 1, 128, 128, 2048);
        llama_kv_cache * kv = cache_of(ctx);

        // Prefill [0, 512) in 128-token ubatches: last ubatch starts at pos0=384, so B stays 128 (sink).
        decode_range(ctx, 0, 512, 128, 11);
        require(kv->get_sj_kvarn_sealed_end(0) == 128, "fixed-tail prefill B should be 128");
        require(kv->get_sj_kvarn_visible_end() == 512, "fixed-tail prefill N should be 512");
        // At pos=512 with B=128, tail=256, group=128: a seal (B -> 256) is due, so ahead_can_stage must decline.
        require(!kv->ahead_can_stage(0, 512, 4), "ahead_can_stage must decline at fixed-tail seal boundary");

        // Normal decode at pos=512 triggers the seal (B -> 256, N -> 513).
        decode_range(ctx, 512, 513, 1, 11);
        require(kv->get_sj_kvarn_sealed_end(0) == 256, "fixed-tail post-seal B should be 256");
        require(kv->get_sj_kvarn_visible_end() == 513, "fixed-tail post-seal N should be 513");
        // Next seal is not due until pos=640 (256 + 256 + 128), so tail_max == 0 must allow staging.
        require(kv->ahead_can_stage(0, 513, 4), "ahead_can_stage must allow fixed-tail non-seal pos");

        // Speculative draft writes [513, 516) then rolls back via seq_rm(0, 513, -1): st.N must drop back to 513.
        decode_range(ctx, 513, 516, 3, 12);
        require(kv->get_sj_kvarn_visible_end() == 516, "spec draft N should be 516");
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 513, -1), "suffix seq_rm above B failed");
        require(kv->get_sj_kvarn_visible_end() == 513, "suffix seq_rm above B must sync st.N back to 513");
        require(kv->ahead_can_stage(0, 513, 4), "ahead_can_stage must stay true after suffix seq_rm rollback");

        // Full draft-ahead lifecycle: stage 4 rows [513..516], roll back CPU metadata, commit 2 catchup + 1 draft row.
        decode_range(ctx, 513, 517, 4, 13);
        require(kv->get_sj_kvarn_sealed_end(0) == 256, "staged draft-ahead decode must not advance B");
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 513, -1), "draft-ahead rollback seq_rm failed");
        require(kv->get_sj_kvarn_visible_end() == 513, "draft-ahead rollback must restore st.N");
        require(kv->ahead_can_stage(0, 513, 3), "ahead_can_stage must allow commit after rollback");
        require(kv->ahead_commit_rows(0, 513, 2, 516, true, ctx), "ahead_commit_rows failed on fixed-tail SJ-KVaRN");
        require(kv->get_sj_kvarn_visible_end() == 516, "ahead_commit_rows must advance st.N to 516");

        // Advance up to the next seal boundary (pos=640) and verify decline -> seal -> re-allow.
        decode_range(ctx, 516, 640, 31, 14);
        require(kv->get_sj_kvarn_sealed_end(0) == 256, "B should still be 256 before pos=640");
        require(!kv->ahead_can_stage(0, 640, 4), "ahead_can_stage must decline at next fixed-tail seal boundary");
        decode_range(ctx, 640, 641, 1, 14);
        require(kv->get_sj_kvarn_sealed_end(0) == 384, "seal at pos=640 must advance B to 384");
        require(kv->ahead_can_stage(0, 641, 4), "ahead_can_stage must re-allow after seal");

        llama_free(ctx);
    }

    // Adaptive-tail SJ-KVaRN (tail=256, tail_max=512): allow below tail_max, decline once due, sync N on seq_rm.
    {
        const sj_cfg cfg = { "4/4 adaptive-tail ahead", 4, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_COUNT, 256, 512, 0, 0 };
        llama_context * ctx = make_ctx(model, cfg, 1, 128, 128, 2048);
        llama_kv_cache * kv = cache_of(ctx);

        decode_range(ctx, 0, 636, 128, 21);
        require(kv->get_sj_kvarn_sealed_end(0) == 128, "adaptive prefill B should be 128");
        require(kv->ahead_can_stage(0, 636, 4), "adaptive-tail below B + tail_max (640) must allow");
        decode_range(ctx, 636, 639, 3, 22);
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, 636, -1), "adaptive suffix seq_rm failed");
        require(kv->get_sj_kvarn_visible_end() == 636, "adaptive suffix seq_rm must sync st.N");
        require(kv->ahead_can_stage(0, 636, 4), "adaptive-tail must allow after seq_rm");

        decode_range(ctx, 636, 640, 4, 23);
        require(!kv->ahead_can_stage(0, 640, 4), "adaptive-tail at B + tail_max (640) must decline");

        llama_free(ctx);
    }

    printf("  [PASS] Regime H: SJ-KVaRN ahead_can_stage + suffix seq_rm st.N sync (fixed + adaptive tail)\n");
}

// Multi-user (2u and 4u) concurrent 8-row SJ-KVaRN 4/4 tree verify + compaction + mixed batch + mid-stream cancellation.
// Verifies bit-exact / zero cross-user leakage vs independent 1-user solo contexts for every user.
static void test_multiuser_sjkvarn(llama_model * model) {
    const sj_cfg cfg = { "4/4 TQ6+F16 MU", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 };
    const float tol = use_gpu() ? 3e-3f : 2e-4f;

    // 4 distinct 8-column tree topologies (DFS pre-order, parent[0]=-1, chain first)
    const int32_t pars[4][8] = {
        { -1, 0, 1, 2, 1, 4, 0, 6 }, // depth 3 chain + depth 3 branch + depth 2 root branch
        { -1, 0, 1, 2, 3, 2, 0, 1 }, // depth 4 chain + branches at depths 2, 0, 1
        { -1, 0, 1, 0, 3, 4, 3, 0 }, // short chain + deep root branch
        { -1, 0, 1, 2, 3, 4, 5, 6 }, // full 8-col chain
    };
    const int32_t deps[4][8] = {
        { 0, 1, 2, 3, 2, 3, 1, 2 },
        { 0, 1, 2, 3, 4, 3, 1, 2 },
        { 0, 1, 2, 1, 2, 3, 2, 1 },
        { 0, 1, 2, 3, 4, 5, 6, 7 },
    };
    // Distinct commit paths in the same batch: 0-accept, branch commit, deep branch, full accept
    const std::vector<int32_t> commits[4] = {
        { 0 },                         // 0-accept (anchor only)
        { 0, 1, 2, 5 },                // branch off depth 2
        { 0, 3, 4, 5 },                // root branch depth 3
        { 0, 1, 2, 3, 4, 5, 6, 7 },    // full accept (all 8 cols)
    };
    // Distinct starting prefix lengths across sink + sealed + tail boundaries
    const llama_pos pfx_len[4] = { 100, 390, 520, 636 };

    for (uint32_t n_users : { 2u, 4u }) {
        for (bool unified : { false, true }) {
            llama_context * ctx_mu = make_ctx(model, cfg, n_users, 128, 256, 2048, unified);
            std::vector<llama_context *> ctx_solo(n_users, nullptr);
            for (uint32_t u = 0; u < n_users; ++u) {
                ctx_solo[u] = make_ctx(model, cfg, 1, 128, 256, 2048, false);
            }

            // Prefill each user with distinct tokens and lengths
            for (uint32_t u = 0; u < n_users; ++u) {
                // Solo
                decode_range(ctx_solo[u], 0, pfx_len[u], 64, (int) (u + 1) * 17);
                // Multi-user (prefill per seq)
                for (llama_pos p = 0; p < pfx_len[u]; p += 64) {
                    const llama_pos end = std::min(pfx_len[u], p + 64);
                    const int32_t nt = (int32_t) (end - p);
                    llama_batch b = llama_batch_init(nt, 0, 1);
                    for (int32_t i = 0; i < nt; ++i) {
                        b.token[i]    = token_at(p + i, (int) (u + 1) * 17);
                        b.pos[i]      = p + i;
                        b.n_seq_id[i] = 1;
                        b.seq_id[i][0] = (llama_seq_id) u;
                        b.logits[i]   = (p + i + 1 == pfx_len[u]) ? 1 : 0;
                    }
                    b.n_tokens = nt;
                    require(llama_decode(ctx_mu, b) == 0, "MU prefill failed");
                    llama_batch_free(b);
                }
            }

            std::vector<llama_pos> pos_cur(n_users);
            for (uint32_t u = 0; u < n_users; ++u) {
                pos_cur[u] = pfx_len[u];
            }

            // Run 3 consecutive multi-user 8-row tree rounds (crossing seals!)
            for (int round = 0; round < 3; ++round) {
                // Arm all users in MU context
                llama_batch bmu = llama_batch_init((int32_t) (n_users * 8), 0, 1);
                int32_t bi = 0;
                std::vector<std::vector<std::vector<float>>> solo_logits(n_users);
                for (uint32_t u = 0; u < n_users; ++u) {
                    const uint32_t t_idx = (u + (uint32_t) round) % 4u;
                    require(llama_tree1seq_set(ctx_mu, (llama_seq_id) u, pars[t_idx], 8), "MU arm failed");
                    require(llama_tree1seq_set(ctx_solo[u], 0, pars[t_idx], 8), "solo arm failed");

                    llama_batch bs = llama_batch_init(8, 0, 1);
                    for (int c = 0; c < 8; ++c) {
                        const llama_token tok = token_at(pos_cur[u] + c + round * 31, (int) (u + 5) * 11 + c);
                        const llama_pos   pos = pos_cur[u] + deps[t_idx][c];
                        bs.token[c]     = tok;
                        bs.pos[c]       = pos;
                        bs.n_seq_id[c]  = 1;
                        bs.seq_id[c][0] = 0;
                        bs.logits[c]    = 1;

                        bmu.token[bi]     = tok;
                        bmu.pos[bi]       = pos;
                        bmu.n_seq_id[bi]  = 1;
                        bmu.seq_id[bi][0] = (llama_seq_id) u;
                        bmu.logits[bi]    = 1;
                        bi++;
                    }
                    bs.n_tokens = 8;
                    require(llama_decode(ctx_solo[u], bs) == 0, "solo tree decode failed");
                    require(llama_tree1seq_declined(ctx_solo[u], 0) == nullptr, "solo tree unexpectedly declined");
                    solo_logits[u].resize(8);
                    for (int c = 0; c < 8; ++c) {
                        const float * lg = llama_get_logits_ith(ctx_solo[u], c);
                        solo_logits[u][c].assign(lg, lg + N_VOCAB);
                    }
                    llama_batch_free(bs);
                }
                bmu.n_tokens = bi;
                require(llama_decode(ctx_mu, bmu) == 0, "MU tree decode failed");
                llama_batch_free(bmu);

                // Verify zero declines and exact logits parity (zero cross-user leakage!)
                for (uint32_t u = 0; u < n_users; ++u) {
                    const char * dec = llama_tree1seq_declined(ctx_mu, (llama_seq_id) u);
                    require(dec == nullptr, std::string("MU tree declined for user ") + std::to_string(u) + ": " + (dec ? dec : ""));
                    for (int c = 0; c < 8; ++c) {
                        const float * lg = llama_get_logits_ith(ctx_mu, (int32_t) (u * 8 + c));
                        float dmax = 0.0f;
                        for (uint32_t v = 0; v < N_VOCAB; ++v) {
                            dmax = std::max(dmax, std::fabs(lg[v] - solo_logits[u][c][v]));
                        }
                        require(dmax <= tol, "MU vs solo tree verify logit mismatch (u=" + std::to_string(u) +
                                ", r=" + std::to_string(round) + ", c=" + std::to_string(c) + ", dmax=" + std::to_string(dmax) + ")");
                    }
                }

                // Commit different path lengths independently per user
                for (uint32_t u = 0; u < n_users; ++u) {
                    const uint32_t t_idx = (u + (uint32_t) round) % 4u;
                    const auto & path = commits[t_idx];
                    require(llama_tree1seq_commit(ctx_mu, (llama_seq_id) u, path.data(), (int32_t) path.size()), "MU commit failed");
                    require(llama_tree1seq_commit(ctx_solo[u], 0, path.data(), (int32_t) path.size()), "solo commit failed");
                    pos_cur[u] += (llama_pos) path.size();
                }

                // Post-commit continuation decode (all users in one batch) + parity check vs solo
                llama_batch bc = llama_batch_init((int32_t) n_users, 0, 1);
                std::vector<std::vector<float>> solo_cont(n_users);
                for (uint32_t u = 0; u < n_users; ++u) {
                    const llama_token tok = token_at(pos_cur[u], (int) (u + 9) * 23);
                    bc.token[u]     = tok;
                    bc.pos[u]       = pos_cur[u];
                    bc.n_seq_id[u]  = 1;
                    bc.seq_id[u][0] = (llama_seq_id) u;
                    bc.logits[u]    = 1;

                    llama_batch bsc = llama_batch_init(1, 0, 1);
                    bsc.token[0] = tok; bsc.pos[0] = pos_cur[u]; bsc.n_seq_id[0] = 1; bsc.seq_id[0][0] = 0; bsc.logits[0] = 1; bsc.n_tokens = 1;
                    require(llama_decode(ctx_solo[u], bsc) == 0, "solo cont decode failed");
                    const float * lg = llama_get_logits_ith(ctx_solo[u], 0);
                    solo_cont[u].assign(lg, lg + N_VOCAB);
                    llama_batch_free(bsc);
                }
                bc.n_tokens = (int32_t) n_users;
                require(llama_decode(ctx_mu, bc) == 0, "MU cont decode failed");
                llama_batch_free(bc);
                for (uint32_t u = 0; u < n_users; ++u) {
                    const float * lg = llama_get_logits_ith(ctx_mu, (int32_t) u);
                    float dmax = 0.0f;
                    for (uint32_t v = 0; v < N_VOCAB; ++v) {
                        dmax = std::max(dmax, std::fabs(lg[v] - solo_cont[u][v]));
                    }
                    require(dmax <= tol, "MU vs solo post-commit logit mismatch (u=" + std::to_string(u) +
                            ", r=" + std::to_string(round) + ", dmax=" + std::to_string(dmax) + ")");
                    pos_cur[u] += 1;
                }
            }

            // Mixed batch test: user 0 = 8-row tree, user 1 = 1-token plain decode (no tree!)
            {
                require(llama_tree1seq_set(ctx_mu, 0, pars[0], 8), "MU mixed arm failed");
                require(llama_tree1seq_set(ctx_solo[0], 0, pars[0], 8), "solo mixed arm failed");
                llama_batch bmix = llama_batch_init(9, 0, 1);
                llama_batch bs0  = llama_batch_init(8, 0, 1);
                for (int c = 0; c < 8; ++c) {
                    const llama_token tok = token_at(pos_cur[0] + c, 77 + c);
                    const llama_pos   pos = pos_cur[0] + deps[0][c];
                    bmix.token[c] = tok; bmix.pos[c] = pos; bmix.n_seq_id[c] = 1; bmix.seq_id[c][0] = 0; bmix.logits[c] = 1;
                    bs0.token[c]  = tok; bs0.pos[c]  = pos; bs0.n_seq_id[c]  = 1; bs0.seq_id[c][0]  = 0; bs0.logits[c]  = 1;
                }
                const llama_token t1 = token_at(pos_cur[1], 88);
                bmix.token[8] = t1; bmix.pos[8] = pos_cur[1]; bmix.n_seq_id[8] = 1; bmix.seq_id[8][0] = 1; bmix.logits[8] = 1;
                bmix.n_tokens = 9;
                bs0.n_tokens  = 8;
                require(llama_decode(ctx_mu, bmix) == 0, "MU mixed decode failed");
                require(llama_tree1seq_declined(ctx_mu, 0) == nullptr, "MU mixed batch unexpectedly declined seq 0 tree");
                require(llama_decode(ctx_solo[0], bs0) == 0, "solo mixed seq0 decode failed");

                llama_batch bs1 = llama_batch_init(1, 0, 1);
                bs1.token[0] = t1; bs1.pos[0] = pos_cur[1]; bs1.n_seq_id[0] = 1; bs1.seq_id[0][0] = 0; bs1.logits[0] = 1; bs1.n_tokens = 1;
                require(llama_decode(ctx_solo[1], bs1) == 0, "solo mixed seq1 decode failed");

                for (int c = 0; c < 8; ++c) {
                    const float * lmu = llama_get_logits_ith(ctx_mu, c);
                    const float * lso = llama_get_logits_ith(ctx_solo[0], c);
                    float dmax = 0.0f;
                    for (uint32_t v = 0; v < N_VOCAB; ++v) dmax = std::max(dmax, std::fabs(lmu[v] - lso[v]));
                    require(dmax <= tol, "MU mixed seq0 tree logit mismatch");
                }
                {
                    const float * lmu = llama_get_logits_ith(ctx_mu, 8);
                    const float * lso = llama_get_logits_ith(ctx_solo[1], 0);
                    float dmax = 0.0f;
                    for (uint32_t v = 0; v < N_VOCAB; ++v) dmax = std::max(dmax, std::fabs(lmu[v] - lso[v]));
                    require(dmax <= tol, "MU mixed seq1 plain decode logit mismatch");
                }
                const int32_t keep_mix[3] = { 0, 1, 4 };
                require(llama_tree1seq_commit(ctx_mu, 0, keep_mix, 3), "MU mixed commit failed");
                require(llama_tree1seq_commit(ctx_solo[0], 0, keep_mix, 3), "solo mixed commit failed");
                pos_cur[0] += 3;
                pos_cur[1] += 1;
                llama_batch_free(bmix);
                llama_batch_free(bs0);
                llama_batch_free(bs1);
            }

            // Mid-stream slot cancellation test: arm seq 1, cancel it via disarm + seq_rm, verify seq 0 continues cleanly
            {
                require(llama_tree1seq_set(ctx_mu, 1, pars[1], 8), "MU cancel-victim arm failed");
                require(!llama_tree1seq_set(ctx_mu, 1, nullptr, 0), "MU cancel-victim disarm");
                require(llama_memory_seq_rm(llama_get_memory(ctx_mu), 1, -1, -1), "MU cancel-victim seq_rm failed");

                require(llama_tree1seq_set(ctx_mu, 0, pars[2], 8), "MU post-cancel seq0 arm failed");
                require(llama_tree1seq_set(ctx_solo[0], 0, pars[2], 8), "solo post-cancel seq0 arm failed");
                llama_batch b0 = llama_batch_init(8, 0, 1);
                for (int c = 0; c < 8; ++c) {
                    b0.token[c] = token_at(pos_cur[0] + c, 123 + c);
                    b0.pos[c]   = pos_cur[0] + deps[2][c];
                    b0.n_seq_id[c] = 1; b0.seq_id[c][0] = 0; b0.logits[c] = 1;
                }
                b0.n_tokens = 8;
                require(llama_decode(ctx_mu, b0) == 0, "MU post-cancel seq0 decode failed");
                require(llama_tree1seq_declined(ctx_mu, 0) == nullptr, "MU post-cancel seq0 declined");
                require(llama_decode(ctx_solo[0], b0) == 0, "solo post-cancel seq0 decode failed");
                for (int c = 0; c < 8; ++c) {
                    const float * lmu = llama_get_logits_ith(ctx_mu, c);
                    const float * lso = llama_get_logits_ith(ctx_solo[0], c);
                    float dmax = 0.0f;
                    for (uint32_t v = 0; v < N_VOCAB; ++v) dmax = std::max(dmax, std::fabs(lmu[v] - lso[v]));
                    require(dmax <= tol, "MU post-cancel seq0 logit mismatch");
                }
                const int32_t k0[2] = { 0, 3 };
                require(llama_tree1seq_commit(ctx_mu, 0, k0, 2), "MU post-cancel seq0 commit failed");
                require(llama_tree1seq_commit(ctx_solo[0], 0, k0, 2), "solo post-cancel seq0 commit failed");
                llama_batch_free(b0);
            }

            llama_free(ctx_mu);
            for (llama_context * c : ctx_solo) {
                llama_free(c);
            }
        }
    }

    printf("  [PASS] Regime I: Multi-user SJ-KVaRN 4/4 (2u/4u, separate+unified, mixed, cancel, zero cross-user leakage)\n");
}

int main(int argc, char ** argv) {
    bool check_lsa   = false;
    bool check_ahead = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--check-lsa") == 0) {
            check_lsa = true;
        } else if (strcmp(argv[i], "--check-ahead") == 0) {
            check_ahead = true;
        }
    }

    llama_backend_init();
    try {
        llama_model * model = make_model();
        if (check_ahead) {
            test_ahead_stage_and_seq_rm(model);
            llama_model_free(model);
            llama_backend_free();
            printf("test-sjkvarn-tree1seq (--check-ahead): PASS\n");
            return 0;
        }
        if (check_lsa) {
            const sj_cfg cfg = { "4/4 LSA", 4, 4, GGML_TYPE_F32, GGML_TYPE_TQ6_0, GGML_TYPE_F16, 256, 512, 0, 0 };
            llama_context * ctx = make_ctx(model, cfg);
            const char * why = llama_tree1seq_unsupported(ctx);
            require(why != nullptr && strstr(why, "LSA") != nullptr,
                    std::string("expected LSA refusal with LLAMA_LSA_MODE set, got: ") + (why ? why : "nullptr"));
            const int32_t par[2] = { -1, 0 };
            require(!llama_tree1seq_set(ctx, 0, par, 2), "LSA arm must fail");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            printf("test-sjkvarn-tree1seq (--check-lsa): PASS\n");
            return 0;
        }

        printf("test-sjkvarn-tree1seq (%s):\n", use_gpu() ? "GPU" : "CPU");
        test_unsupported_matrix(model);
        test_flag_off_unarmed(model);
        test_regimes(model);
        test_sink_straddle(model);
        test_declined_split_ubatch(model);
        test_multi_round(model);
        test_ahead_stage_and_seq_rm(model);
        test_multiuser_sjkvarn(model);
        llama_model_free(model);
    } catch (const std::exception & err) {
        fprintf(stderr, "FAIL: %s\n", err.what());
        llama_backend_free();
        return 1;
    }

    llama_backend_free();
    printf("test-sjkvarn-tree1seq: ALL PASS\n");
    return 0;
}
