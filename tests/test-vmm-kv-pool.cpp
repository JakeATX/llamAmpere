// Clean-room unit tests for:
//   1. Single-Range Interleaved VMM KV Pool (LLAMA_KV_VMM_POOL=1)
//   2. 0-MiB Idle Per-Slot Recurrent & Staging State (LLAMA_SLOT_STATE_LAZY=1)

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "llama-vmm-pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++n_fail; \
    } \
} while (0)

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

struct mem_io_writer : public llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        buf.insert(buf.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t pos = buf.size();
        buf.resize(pos + size);
        if (size > 0) {
            ggml_backend_tensor_get(tensor, buf.data() + pos, offset, size);
        }
    }

    size_t n_bytes() override {
        return buf.size();
    }
};

struct mem_io_reader : public llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;

    explicit mem_io_reader(const std::vector<uint8_t> & b) : buf(b) {}

    void read(void * dst, size_t size) override {
        if (pos + size > buf.size()) {
            throw std::runtime_error("truncated test stream");
        }
        if (size > 0) {
            std::memcpy(dst, buf.data() + pos, size);
            pos += size;
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (pos + size > buf.size()) {
            throw std::runtime_error("truncated test stream");
        }
        if (size > 0) {
            ggml_backend_tensor_set(tensor, buf.data() + pos, offset, size);
            pos += size;
        }
    }

    size_t n_bytes() override { return pos; }
    size_t n_left()  override { return buf.size() - pos; }
};

static void init_attn_model(llama_model & model, uint32_t n_layer, uint32_t head_dim, uint32_t n_head_kv) {
    model.hparams = {};
    model.hparams.n_layer_all        = n_layer;
    model.hparams.n_embd_head_k_full = head_dim;
    model.hparams.n_embd_head_v_full = head_dim;
    model.hparams.n_head_arr.fill(n_head_kv * 4);
    model.hparams.n_head_kv_arr.fill(n_head_kv);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void init_recr_model(llama_model & model, uint32_t n_layer, uint32_t d_inner, uint32_t d_state, uint32_t d_conv) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_head_arr.fill(0);
    model.hparams.n_head_kv_arr.fill(0);
    model.hparams.ssm_d_inner = d_inner;
    model.hparams.ssm_d_state = d_state;
    model.hparams.ssm_d_conv  = d_conv;
    model.hparams.ssm_n_group = 1;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void init_shortconv_model(llama_model & model, uint32_t n_layer, uint32_t n_channels, uint32_t l_cache) {
    model.hparams = {};
    model.hparams.n_layer_all         = n_layer;
    model.hparams.n_head_arr.fill(0);
    model.hparams.n_head_kv_arr.fill(0);
    model.hparams.n_sconv_channels    = n_channels;
    model.hparams.n_shortconv_l_cache = l_cache;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void fill_pattern(std::vector<uint8_t> & out, uint32_t layer, uint32_t stream, uint32_t cell, uint32_t tag) {
    const uint32_t seed = (layer + 1u) * 2654435761u ^ (stream + 3u) * 2246822519u ^ (cell + 7u) * 3266489917u ^ (tag * 668265263u);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>((seed + static_cast<uint32_t>(i * 31u + 17u)) & 0xFFu);
    }
}

static void fill_f32_pattern(std::vector<float> & out, uint32_t seed) {
    uint32_t x = seed * 1664525u + 1013904223u;
    for (size_t i = 0; i < out.size(); ++i) {
        x = x * 1664525u + 1013904223u;
        const float v = ((float) ((int32_t) (x >> 16) - 32768)) / 32768.0f;
        out[i] = v * 0.5f;
    }
}

static llama_memory_context_ptr init_single_ubatch_ctx(
        llama_memory_i & mem,
        llama_seq_id     seq_id,
        llama_pos        pos0,
        uint32_t         n_tok,
        uint32_t         n_seq_max) {
    llama_batch_ext batch((int32_t) n_tok, 1, 1, (llama_seq_id) std::max<uint32_t>(n_seq_max, (uint32_t) seq_id + 1u), nullptr, 0, 1);
    const float embd = 0.0f;
    for (uint32_t i = 0; i < n_tok; ++i) {
        const llama_pos p = pos0 + (llama_pos) i;
        const int32_t idx = batch.add_token(seq_id);
        CHECK(idx >= 0);
        CHECK(batch.set_token_embd(idx, { &embd, 1, 1 }));
        CHECK(batch.set_token_pos(idx, &p));
        CHECK(batch.set_output(idx, i + 1 == n_tok));
    }
    llama_vocab vocab;
    llama_batch_allocr balloc(1);
    CHECK(balloc.init(batch, vocab, false));
    auto mctx = mem.init_batch(balloc, n_tok, false);
    CHECK(mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
    return mctx;
}

// Applies all ubatches of a batch (exhausts mctx; does not return it).
static void apply_tokens(
        llama_memory_i & mem,
        llama_seq_id     seq_id,
        llama_pos        pos0,
        uint32_t         n_tok,
        uint32_t         n_seq_max,
        uint32_t         n_ubatch = 0) {
    if (n_ubatch == 0) {
        n_ubatch = n_tok;
    }
    llama_batch_ext batch((int32_t) n_tok, 1, 1, (llama_seq_id) std::max<uint32_t>(n_seq_max, (uint32_t) seq_id + 1u), nullptr, 0, 1);
    const float embd = 0.0f;
    for (uint32_t i = 0; i < n_tok; ++i) {
        const llama_pos p = pos0 + (llama_pos) i;
        const int32_t idx = batch.add_token(seq_id);
        CHECK(idx >= 0);
        CHECK(batch.set_token_embd(idx, { &embd, 1, 1 }));
        CHECK(batch.set_token_pos(idx, &p));
        CHECK(batch.set_output(idx, i + 1 == n_tok));
    }
    llama_vocab vocab;
    llama_batch_allocr balloc(1);
    CHECK(balloc.init(batch, vocab, false));
    auto mctx = mem.init_batch(balloc, n_ubatch, false);
    CHECK(mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
    if (mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
        do {
            CHECK(mctx->apply());
        } while (mctx->next());
    }
}

// Applies a single-ubatch batch and leaves i_cur == 0 valid on the returned context for graph building.
static llama_memory_context_ptr apply_single_ubatch_keep_ctx(
        llama_memory_i & mem,
        llama_seq_id     seq_id,
        llama_pos        pos0,
        uint32_t         n_tok,
        uint32_t         n_seq_max) {
    auto mctx = init_single_ubatch_ctx(mem, seq_id, pos0, n_tok, n_seq_max);
    if (mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
        CHECK(mctx->apply());
    }
    return mctx;
}

static void test_planner_cpu() {
    std::printf("[test] planner alignment, LCM strides, non-overlap, and 32-bit total slab cap...\n");

    // 32 layers Q8_0 (type_size=34) K + Q4_0 (type_size=18) V -> single slab under 1.9 GiB
    std::vector<llama_vmm_layer_spec> specs;
    for (uint32_t il = 0; il < 32; ++il) {
        specs.push_back({ il, ggml_row_size(GGML_TYPE_Q8_0, 512), ggml_row_size(GGML_TYPE_Q4_0, 512),
                          ggml_type_size(GGML_TYPE_Q8_0), ggml_type_size(GGML_TYPE_Q4_0), true });
    }
    const auto slabs = llama_vmm_build_interleave_plan(specs, 4096, 4);
    CHECK(slabs.size() == 1);
    if (!slabs.empty()) {
        const auto & pl = slabs[0];
        CHECK(pl.layers.size() == 32);
        CHECK(pl.cell_stride % 256 == 0);
        CHECK(pl.cell_stride % ggml_type_size(GGML_TYPE_Q8_0) == 0);
        CHECK(pl.cell_stride % ggml_type_size(GGML_TYPE_Q4_0) == 0);
        CHECK(pl.stream_stride == 4096ull * pl.cell_stride);
        CHECK(pl.total_bytes == 4ull * pl.stream_stride);
        CHECK(pl.total_bytes <= (size_t(1920) << 20));

        // Verify exact 256-byte row alignment and strict non-overlap across all 32 layers
        std::vector<std::pair<size_t, size_t>> intervals;
        for (size_t i = 0; i < pl.layers.size(); ++i) {
            CHECK(pl.layers[i].k_off % 256 == 0);
            CHECK(pl.layers[i].v_off % 256 == 0);
            intervals.push_back({ pl.layers[i].k_off, pl.layers[i].k_off + specs[i].k_row_bytes });
            intervals.push_back({ pl.layers[i].v_off, pl.layers[i].v_off + specs[i].v_row_bytes });
        }
        std::sort(intervals.begin(), intervals.end());
        for (size_t i = 1; i < intervals.size(); ++i) {
            CHECK(intervals[i - 1].second <= intervals[i].first);
        }
        CHECK(intervals.back().second <= pl.cell_stride);
    }

    // Large total multi-stream footprint (> 1.9 GiB across 8 streams, even though 1 stream < 1.9 GiB)
    // MUST split so every slab's total_bytes <= 1920 MiB (protects 32-bit fused RoPE+SET_ROWS offsets).
    std::vector<llama_vmm_layer_spec> multi_specs;
    for (uint32_t il = 0; il < 48; ++il) {
        multi_specs.push_back({ il, ggml_row_size(GGML_TYPE_F16, 1024), ggml_row_size(GGML_TYPE_F16, 1024),
                                ggml_type_size(GGML_TYPE_F16), ggml_type_size(GGML_TYPE_F16), true });
    }
    const auto multi_slabs = llama_vmm_build_interleave_plan(multi_specs, 4096, 8);
    CHECK(multi_slabs.size() >= 3);
    size_t total_layers = 0;
    for (const auto & pl : multi_slabs) {
        CHECK(pl.total_bytes <= (size_t(1920) << 20));
        CHECK(pl.stream_stride <= pl.total_bytes);
        CHECK(pl.cell_stride % 256 == 0);
        total_layers += pl.layers.size();
    }
    CHECK(total_layers == 48);

    // Overflow checks on checked alignment & LCM helpers
    size_t out_val = 0;
    CHECK(!llama_vmm_align_up_checked(SIZE_MAX - 10, 256, out_val));
    CHECK(llama_vmm_align_up_checked(257, 256, out_val) && out_val == 512);
    CHECK(!llama_vmm_lcm_checked(SIZE_MAX / 2 + 1, 3, out_val));
    CHECK(llama_vmm_lcm_checked(256, 34, out_val) && out_val == 4352);
}

static void test_cpu_fallback() {
    std::printf("[test] clean fallback when flags are OFF or GPU VMM is unavailable (CPU)...\n");

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_attn_model(*model, 8, 128, 2);

    set_env_var("LLAMA_KV_VMM_POOL", "0");
    set_env_var("LLAMA_SLOT_STATE_LAZY", "0");
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 512, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        CHECK(!kv.vmm_pool_on());
        CHECK(!kv.sj_lazy_on());
    }

    // Flags ON, CPU backend -> must fall back cleanly to standard allocation with zero errors
    set_env_var("LLAMA_KV_VMM_POOL", "1");
    set_env_var("LLAMA_SLOT_STATE_LAZY", "1");
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 512, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        CHECK(!kv.vmm_pool_on());
        CHECK(kv.vmm_pool_mapped_bytes() == 0);
    }
    {
        std::unique_ptr<llama_model> rmodel(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
        init_recr_model(*rmodel, 4, 256, 16, 4);
        llama_memory_recurrent recr(*rmodel, false, GGML_TYPE_F32, GGML_TYPE_F32,
                false, 4, 4, 0, false, nullptr);
        CHECK(!recr.lazy_slot_state_on());
        CHECK(recr.lazy_mapped_bytes() == 0);
    }

    set_env_var("LLAMA_KV_VMM_POOL", nullptr);
    set_env_var("LLAMA_SLOT_STATE_LAZY", nullptr);
}

static ggml_backend_dev_t find_vmm_gpu_dev() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (llama_vmm_elastic_buft(dev) != nullptr) {
            return dev;
        }
    }
    return nullptr;
}

static std::vector<float> run_kv_kernel_graph(
        ggml_backend_t                 be,
        const llama_kv_cache_context * mctx_kv,
        uint32_t                       n_layer,
        uint32_t                       head_dim,
        uint32_t                       n_head_kv,
        uint32_t                       n_head_q,
        uint32_t                       n_tok,
        bool                           use_rope_k,
        const std::vector<float>     & k_data,
        const std::vector<float>     & v_data,
        const std::vector<float>     & q_data) {
    const uint32_t n_kv      = mctx_kv->get_n_kv();
    const uint32_t n_tok_pad = GGML_PAD(n_tok, 64u);

    const size_t mem_sz = ggml_tensor_overhead() * (n_layer * 28 + 64) + ggml_graph_overhead_custom(4096, false);
    std::vector<uint8_t> gmem(mem_sz);
    ggml_init_params gp = { mem_sz, gmem.data(), true };
    ggml_context * ctx = ggml_init(gp);
    GGML_ASSERT(ctx != nullptr);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * k_idxs = mctx_kv->build_input_k_idxs(ctx, mctx_kv->get_ubatch());
    ggml_tensor * q_in   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_tok, n_head_q, 1);
    ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tok_pad, 1, 1);
    ggml_tensor * pos_in = use_rope_k ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok) : nullptr;
    ggml_set_input(k_idxs);
    ggml_set_input(q_in);
    ggml_set_input(mask);
    if (pos_in) {
        ggml_set_input(pos_in);
    }

    std::vector<ggml_tensor *> k_ins(n_layer), v_ins(n_layer), fa_outs(n_layer);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    for (uint32_t il = 0; il < n_layer; ++il) {
        k_ins[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tok);
        v_ins[il] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_head_kv, n_tok);
        ggml_set_input(k_ins[il]);
        ggml_set_input(v_ins[il]);

        // When use_rope_k is true, exercises CUDA fused ROPE + VIEW + SET_ROWS into strided VMM K storage.
        ggml_tensor * k_src = use_rope_k
                ? ggml_rope_ext(ctx, k_ins[il], pos_in, nullptr, (int) head_dim, 0, 1024, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)
                : k_ins[il];
        ggml_tensor * k_set = mctx_kv->cpy_k(ctx, k_src, k_idxs, (int32_t) il);
        ggml_tensor * v_set = mctx_kv->cpy_v(ctx, v_ins[il], k_idxs, (int32_t) il);
        ggml_build_forward_expand(gf, k_set);
        ggml_build_forward_expand(gf, v_set);

        ggml_tensor * k_view = ggml_permute(ctx, mctx_kv->get_k(ctx, (int32_t) il), 0, 2, 1, 3);
        ggml_tensor * v_view = ggml_permute(ctx, mctx_kv->get_v(ctx, (int32_t) il), 0, 2, 1, 3);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q_in, k_view, v_view, mask, scale, 0.0f, 0.0f);
        CHECK(ggml_prec_set_acc(fa, GGML_PREC_F32));
        ggml_set_output(fa);
        ggml_build_forward_expand(gf, fa);
        fa_outs[il] = fa;
    }

    ggml_gallocr_t gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    CHECK(ggml_gallocr_alloc_graph(gallocr, gf));

    // set_input_k_idxs requires a host-backed tensor; populate a host staging tensor and upload to GPU.
    {
        ggml_init_params hp = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * hctx = ggml_init(hp);
        ggml_tensor * hk = ggml_new_tensor(hctx, k_idxs->type, GGML_MAX_DIMS, k_idxs->ne);
        ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
        CHECK(hbuf != nullptr);
        mctx_kv->set_input_k_idxs(hk, &mctx_kv->get_ubatch());
        ggml_backend_tensor_set(k_idxs, hk->data, 0, ggml_nbytes(k_idxs));
        ggml_backend_buffer_free(hbuf);
        ggml_free(hctx);
    }
    ggml_backend_tensor_set(q_in, q_data.data(), 0, q_data.size() * sizeof(float));
    if (pos_in) {
        std::vector<int32_t> pos_h(n_tok);
        std::iota(pos_h.begin(), pos_h.end(), 0);
        ggml_backend_tensor_set(pos_in, pos_h.data(), 0, pos_h.size() * sizeof(int32_t));
    }

    std::vector<ggml_fp16_t> mask_h((size_t) n_kv * n_tok_pad);
    const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
    for (uint32_t r = 0; r < n_tok_pad; ++r) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            const bool active = r < n_tok && c <= r;
            mask_h[(size_t) r * n_kv + c] = active ? zero_f16 : ninf_f16;
        }
    }
    ggml_backend_tensor_set(mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));

    const size_t kv_layer_elems = (size_t) head_dim * n_head_kv * n_tok;
    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_backend_tensor_set(k_ins[il], k_data.data() + il * kv_layer_elems, 0, kv_layer_elems * sizeof(float));
        ggml_backend_tensor_set(v_ins[il], v_data.data() + il * kv_layer_elems, 0, kv_layer_elems * sizeof(float));
    }

    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(be);

    const size_t out_layer_elems = (size_t) ggml_nelements(fa_outs[0]);
    std::vector<float> all_out(n_layer * out_layer_elems);
    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_backend_tensor_get(fa_outs[il], all_out.data() + il * out_layer_elems, 0, out_layer_elems * sizeof(float));
    }

    ggml_gallocr_free(gallocr);
    ggml_free(ctx);
    return all_out;
}

static void test_cuda_vmm_kernel_bit_exact(ggml_backend_dev_t gpu_dev) {
    std::printf("[test] CUDA real kernels (Q8_0 set_rows + F16 fused ROPE+SET_ROWS multi-stream + FlashAttention) bit-exact vs baseline...\n");

    const uint32_t n_layer   = 8;
    const uint32_t head_dim  = 128;
    const uint32_t n_head_kv = 2;
    const uint32_t n_head_q  = 8;
    const uint32_t n_tok     = 64;

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_attn_model(*model, n_layer, head_dim, n_head_kv);

    ggml_backend_t be = ggml_backend_dev_init(gpu_dev, nullptr);
    CHECK(be != nullptr);
    if (be == nullptr) {
        return;
    }

    std::vector<float> k_data((size_t) n_layer * head_dim * n_head_kv * n_tok);
    std::vector<float> v_data((size_t) n_layer * head_dim * n_head_kv * n_tok);
    std::vector<float> q_data((size_t) head_dim * n_tok * n_head_q);
    fill_f32_pattern(k_data, 101);
    fill_f32_pattern(v_data, 202);
    fill_f32_pattern(q_data, 303);

    // Case A: Single-stream Q8_0 (exercises quantized set_rows LCM stride + FlashAttention + pointer stability across unmap/remap)
    {
        set_env_var("LLAMA_KV_VMM_POOL", "0");
        std::vector<float> ref_out;
        {
            llama_kv_cache kv_ref(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    /*v_trans=*/false, /*offload=*/true, /*unified=*/true,
                    /*kv_size=*/1024, /*n_seq_max=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                    nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                    llama_sj_kvarn_config(), false, false, gpu_dev);
            CHECK(!kv_ref.vmm_pool_on());
            auto mctx = apply_single_ubatch_keep_ctx(kv_ref, 0, 0, n_tok, 1);
            const auto * mctx_kv = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
            CHECK(mctx_kv != nullptr);
            ref_out = run_kv_kernel_graph(be, mctx_kv, n_layer, head_dim, n_head_kv, n_head_q, n_tok, false, k_data, v_data, q_data);
        }

        set_env_var("LLAMA_KV_VMM_POOL", "1");
        {
            llama_kv_cache kv_vmm(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    /*v_trans=*/false, /*offload=*/true, /*unified=*/true,
                    /*kv_size=*/1024, /*n_seq_max=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                    nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                    llama_sj_kvarn_config(), false, false, gpu_dev);
            kv_vmm.vmm_pool_bind_backend(be);
            CHECK(kv_vmm.vmm_pool_on());
            CHECK(kv_vmm.vmm_pool_mapped_bytes() == 0);
            CHECK(kv_vmm.tree1seq_unsupported() != nullptr);

            std::vector<void *> k_ptrs(n_layer), v_ptrs(n_layer);
            for (uint32_t il = 0; il < n_layer; ++il) {
                k_ptrs[il] = kv_vmm.get_k_storage(il)->data;
                v_ptrs[il] = kv_vmm.get_v_storage(il)->data;
                CHECK(k_ptrs[il] != nullptr && v_ptrs[il] != nullptr);
            }

            {
                auto mctx = apply_single_ubatch_keep_ctx(kv_vmm, 0, 0, n_tok, 1);
                const auto * mctx_kv = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
                CHECK(mctx_kv != nullptr);
                auto vmm_out = run_kv_kernel_graph(be, mctx_kv, n_layer, head_dim, n_head_kv, n_head_q, n_tok, false, k_data, v_data, q_data);
                CHECK(vmm_out.size() == ref_out.size());
                CHECK(std::memcmp(vmm_out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);
            }

            // Unmap back to 0 MiB -> reactivate -> verify identical pointers and bit-exact second run
            CHECK(kv_vmm.seq_rm(0, -1, -1));
            CHECK(kv_vmm.vmm_pool_mapped_bytes() == 0);
            for (uint32_t il = 0; il < n_layer; ++il) {
                CHECK(kv_vmm.get_k_storage(il)->data == k_ptrs[il]);
                CHECK(kv_vmm.get_v_storage(il)->data == v_ptrs[il]);
            }
            {
                auto mctx = apply_single_ubatch_keep_ctx(kv_vmm, 0, 0, n_tok, 1);
                const auto * mctx_kv = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
                auto vmm_out2 = run_kv_kernel_graph(be, mctx_kv, n_layer, head_dim, n_head_kv, n_head_q, n_tok, false, k_data, v_data, q_data);
                CHECK(std::memcmp(vmm_out2.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);
            }
        }
    }

    // Case B: Multi-stream F16 on stream 2 (sinfo.s0 == 2, streams 0/1/3 idle at 0 MiB) with fused ROPE + VIEW + SET_ROWS
    {
        set_env_var("LLAMA_KV_VMM_POOL", "0");
        std::vector<float> ref_ms;
        {
            llama_kv_cache kv_ref(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                    /*kv_size=*/1024, /*n_seq_max=*/4, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                    nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                    llama_sj_kvarn_config(), false, false, gpu_dev);
            auto mctx = apply_single_ubatch_keep_ctx(kv_ref, 2, 0, n_tok, 4);
            const auto * mctx_kv = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
            CHECK(mctx_kv != nullptr);
            ref_ms = run_kv_kernel_graph(be, mctx_kv, n_layer, head_dim, n_head_kv, n_head_q, n_tok, true, k_data, v_data, q_data);
        }

        set_env_var("LLAMA_KV_VMM_POOL", "1");
        {
            llama_kv_cache kv_vmm(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                    /*kv_size=*/1024, /*n_seq_max=*/4, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                    nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                    llama_sj_kvarn_config(), false, false, gpu_dev);
            kv_vmm.vmm_pool_bind_backend(be);
            CHECK(kv_vmm.vmm_pool_on());
            CHECK(kv_vmm.vmm_pool_mapped_bytes() == 0);

            auto mctx = apply_single_ubatch_keep_ctx(kv_vmm, 2, 0, n_tok, 4);
            const auto * mctx_kv = dynamic_cast<const llama_kv_cache_context *>(mctx.get());
            CHECK(mctx_kv != nullptr);
            auto vmm_ms = run_kv_kernel_graph(be, mctx_kv, n_layer, head_dim, n_head_kv, n_head_q, n_tok, true, k_data, v_data, q_data);
            CHECK(vmm_ms.size() == ref_ms.size());
            CHECK(std::memcmp(vmm_ms.data(), ref_ms.data(), ref_ms.size() * sizeof(float)) == 0);

            // Release stream 2 -> back to 0 MiB
            CHECK(kv_vmm.seq_rm(2, -1, -1));
            CHECK(kv_vmm.vmm_pool_mapped_bytes() == 0);
        }
    }

    ggml_backend_free(be);
    set_env_var("LLAMA_KV_VMM_POOL", nullptr);
}

static void test_cuda_vmm_kv_pool(ggml_backend_dev_t gpu_dev) {
    std::printf("[test] CUDA single-range interleaved VMM KV pool (32L growth/shrink/state_clear/b1_undo/state I/O/multi-slab/no_alloc)...\n");

    const uint32_t n_layer   = 32;
    const uint32_t head_dim  = 128;
    const uint32_t n_head_kv = 2; // 512 B/row F16 K + 512 B/row F16 V per layer

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_attn_model(*model, n_layer, head_dim, n_head_kv);

    set_env_var("LLAMA_KV_VMM_POOL", "1");

    // Part 0: no_alloc memory_breakdown accounts for exact Q8_0 LCM stride padding (> raw_q8)
    {
        llama_kv_cache kv_dry(*model, /*no_alloc=*/true, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/true,
                /*kv_size=*/2048, /*n_seq_max=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                llama_sj_kvarn_config(), false, false, gpu_dev);
        auto bd = kv_dry.memory_breakdown();
        auto * dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
        const size_t rk_q8 = ggml_row_size(GGML_TYPE_Q8_0, head_dim * n_head_kv);
        const size_t raw_q8 = (size_t) n_layer * 2048ull * 2ull * rk_q8;
        std::vector<llama_vmm_layer_spec> specs;
        for (uint32_t il = 0; il < n_layer; ++il) {
            specs.push_back({ il, rk_q8, rk_q8, ggml_type_size(GGML_TYPE_Q8_0), ggml_type_size(GGML_TYPE_Q8_0), true });
        }
        const auto plans = llama_vmm_build_interleave_plan(specs, 2048, 1);
        size_t expected_plan_bytes = 0;
        for (const auto & pl : plans) {
            expected_plan_bytes += pl.total_bytes;
        }
        CHECK(expected_plan_bytes > raw_q8);
        CHECK(bd[dev_buft] >= expected_plan_bytes);
    }

    // Part 1: 32-layer F16 unified cache -> single VMM reservation, growth, bit-exact across layers, shrink, state_clear, b1_undo, state I/O
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/true,
                /*kv_size=*/4096, /*n_seq_max=*/4, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                llama_sj_kvarn_config(), false, false, gpu_dev);

        CHECK(kv.vmm_pool_on());
        CHECK(kv.vmm_pool_n_slabs() == 1);
        CHECK(kv.vmm_pool_mapped_bytes() == 0); // 0 MiB at boot
        CHECK(kv.vmm_pool_reserved_bytes() > 0);
        CHECK(!kv.get_can_shift());

        // b1_undo_mark -> apply -> b1_undo must unmap back to 0 MiB
        {
            auto mctx = init_single_ubatch_ctx(kv, 0, 0, 64, 4);
            auto * mctx_kv = dynamic_cast<llama_kv_cache_context *>(mctx.get());
            CHECK(mctx_kv != nullptr);
            CHECK(mctx_kv->b1_undo_mark(/*whole=*/true));
            CHECK(mctx_kv->apply());
            CHECK(kv.vmm_pool_mapped_bytes() > 0);
            mctx_kv->b1_undo();
            CHECK(kv.vmm_pool_mapped_bytes() == 0);
        }

        // Grow to 64 tokens (padded to 256 cells): with 32 layers interleaved in ONE VMM range,
        // 256 cells * 32 * 1024 B = 8 MiB (vs 32 * 2 MiB = 64 MiB with per-layer VMM ranges!)
        apply_tokens(kv, 0, 0, 64, 4);
        const size_t mapped_64 = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_64 > 0);
        CHECK(mapped_64 < (size_t) n_layer * (size_t(2) << 20));
        std::printf("  [32L F16 unified] boot=0.00 MiB, 64 tok (256 padded)=%.2f MiB (per-layer floor would be >= %.0f MiB)\n",
                mapped_64 / 1048576.0, (double) n_layer * 2.0);

        // Write unique deterministic data to ALL 32 layers' K and V at cells [0, 64)
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * tk = kv.get_k_storage(il);
            ggml_tensor * tv = kv.get_v_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            const size_t rv = ggml_row_size(tv->type, tv->ne[0]);
            CHECK(tk->nb[1] == kv.vmm_pool_cell_stride(0));
            CHECK(tv->nb[1] == kv.vmm_pool_cell_stride(0));
            std::vector<uint8_t> buf_k(rk), buf_v(rv);
            for (uint32_t c = 0; c < 64; ++c) {
                fill_pattern(buf_k, il, 0, c, 1);
                fill_pattern(buf_v, il, 0, c, 2);
                ggml_backend_tensor_set(tk, buf_k.data(), (size_t) c * tk->nb[1], rk);
                ggml_backend_tensor_set(tv, buf_v.data(), (size_t) c * tv->nb[1], rv);
            }
        }

        // Add seq 1 in cells [64, 576), then exercise state_clear(1) -> must NOT fault on unmapped tail
        // and must preserve seq 0 bit-exact across all 32 layers!
        apply_tokens(kv, 1, 0, 512, 4);
        const size_t mapped_with_s1 = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_with_s1 > mapped_64);
        kv.state_clear(1);
        CHECK(kv.vmm_pool_mapped_bytes() == mapped_64);

        // Verify seq 0 bit-exact across all 32 layers after state_clear(1)
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * tk = kv.get_k_storage(il);
            ggml_tensor * tv = kv.get_v_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            const size_t rv = ggml_row_size(tv->type, tv->ne[0]);
            std::vector<uint8_t> exp_k(rk), got_k(rk), exp_v(rv), got_v(rv);
            for (uint32_t c = 0; c < 64; ++c) {
                fill_pattern(exp_k, il, 0, c, 1);
                fill_pattern(exp_v, il, 0, c, 2);
                ggml_backend_tensor_get(tk, got_k.data(), (size_t) c * tk->nb[1], rk);
                ggml_backend_tensor_get(tv, got_v.data(), (size_t) c * tv->nb[1], rv);
                CHECK(got_k == exp_k);
                CHECK(got_v == exp_v);
            }
        }

        // Grow seq 0 to 1,024 tokens -> mapped VRAM grows cleanly while [0, 64) stays bit-exact
        apply_tokens(kv, 0, 64, 960, 4);
        const size_t mapped_1024 = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_1024 > mapped_64);
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * tk = kv.get_k_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            std::vector<uint8_t> exp_k(rk), got_k(rk);
            fill_pattern(exp_k, il, 0, 63, 1);
            ggml_backend_tensor_get(tk, got_k.data(), 63ull * tk->nb[1], rk);
            CHECK(got_k == exp_k);
        }

        // Shrink back to 64 tokens via seq_rm -> mapped VRAM drops back to mapped_64
        CHECK(kv.seq_rm(0, 64, -1));
        const size_t mapped_shrunk = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_shrunk == mapped_64);
        std::printf("  [32L F16 unified] 1024 tok=%.2f MiB -> seq_rm(64..)=%.2f MiB\n",
                mapped_1024 / 1048576.0, mapped_shrunk / 1048576.0);

        // State save -> state_clear(0) (drops to 0 MiB without CUDA fault) -> state restore -> bit-exact
        mem_io_writer writer;
        kv.state_write(writer, 0);
        CHECK(writer.n_bytes() > 0);
        kv.state_clear(0);
        CHECK(kv.vmm_pool_mapped_bytes() == 0);

        mem_io_reader reader(writer.buf);
        kv.state_read(reader, 0);
        CHECK(kv.vmm_pool_mapped_bytes() == mapped_64);
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * tk = kv.get_k_storage(il);
            ggml_tensor * tv = kv.get_v_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            const size_t rv = ggml_row_size(tv->type, tv->ne[0]);
            std::vector<uint8_t> exp_k(rk), got_k(rk), exp_v(rv), got_v(rv);
            for (uint32_t c : { 0u, 31u, 63u }) {
                fill_pattern(exp_k, il, 0, c, 1);
                fill_pattern(exp_v, il, 0, c, 2);
                ggml_backend_tensor_get(tk, got_k.data(), (size_t) c * tk->nb[1], rk);
                ggml_backend_tensor_get(tv, got_v.data(), (size_t) c * tv->nb[1], rv);
                CHECK(got_k == exp_k);
                CHECK(got_v == exp_v);
            }
        }

        kv.clear(true);
        CHECK(kv.vmm_pool_mapped_bytes() == 0);
    }

    // Part 2: Multi-stream Q8_0 (n_stream = 8, non-unified) -> idle streams stay at 0 MiB
    {
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                /*kv_size=*/2048, /*n_seq_max=*/8, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                llama_sj_kvarn_config(), false, false, gpu_dev);

        CHECK(kv.vmm_pool_on());
        CHECK(kv.vmm_pool_n_slabs() == 1);
        CHECK(kv.vmm_pool_mapped_bytes() == 0);
        CHECK(kv.vmm_pool_cell_stride(0) % ggml_type_size(GGML_TYPE_Q8_0) == 0);

        // Non-adjacent simultaneous active streams (0 and 6): streams 1..5 and 7 stay unmapped!
        apply_tokens(kv, 0, 0, 128, 8);
        const size_t mapped_1slot = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_1slot > 0 && mapped_1slot < kv.vmm_pool_reserved_bytes() / 4);

        apply_tokens(kv, 6, 0, 128, 8);
        const size_t mapped_2slot = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_2slot == 2 * mapped_1slot);

        // Write distinct data to streams 0 and 6 across layers 0 and 31
        for (uint32_t il : { 0u, 31u }) {
            ggml_tensor * tk = kv.get_k_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            std::vector<uint8_t> b0(rk), b6(rk), g0(rk), g6(rk);
            fill_pattern(b0, il, 0, 17, 11);
            fill_pattern(b6, il, 6, 17, 11);
            ggml_backend_tensor_set(tk, b0.data(), 0ull * tk->nb[2] + 17ull * tk->nb[1], rk);
            ggml_backend_tensor_set(tk, b6.data(), 6ull * tk->nb[2] + 17ull * tk->nb[1], rk);
            ggml_backend_tensor_get(tk, g0.data(), 0ull * tk->nb[2] + 17ull * tk->nb[1], rk);
            ggml_backend_tensor_get(tk, g6.data(), 6ull * tk->nb[2] + 17ull * tk->nb[1], rk);
            CHECK(g0 == b0);
            CHECK(g6 == b6);
        }

        // Chained deferred seq_cp(0 -> 1 -> 2) with intermediate removals BEFORE update():
        // stream 0 must stay mapped until copy completes, and state_write(2) -> state_read(4)
        // must reproduce stream 0's exact K/V data across layers!
        kv.seq_cp(0, 1, -1, -1);
        kv.seq_cp(1, 2, -1, -1);
        CHECK(kv.seq_rm(1, -1, -1));
        CHECK(kv.seq_rm(0, -1, -1));
        CHECK(kv.vmm_pool_mapped_bytes() >= mapped_2slot);
        {
            mem_io_writer cp_writer;
            kv.state_write(cp_writer, 2);
            CHECK(cp_writer.n_bytes() > 0);
            mem_io_reader cp_reader(cp_writer.buf);
            kv.state_read(cp_reader, 4);
            for (uint32_t il : { 0u, 31u }) {
                ggml_tensor * tk = kv.get_k_storage(il);
                const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
                std::vector<uint8_t> exp(rk), got(rk);
                fill_pattern(exp, il, 0, 17, 11);
                ggml_backend_tensor_get(tk, got.data(), 4ull * tk->nb[2] + 17ull * tk->nb[1], rk);
                CHECK(got == exp);
            }
            CHECK(kv.seq_rm(4, -1, -1));
        }
        // seq_keep(6) in multi-stream mode must clear other streams (0, 2), prune abandoned copies, and shrink to 1-slot!
        kv.seq_keep(6);
        CHECK(kv.vmm_pool_mapped_bytes() == mapped_1slot);

        // Release stream 6 -> mapped VRAM drops straight to 0 MiB even without clear()!
        CHECK(kv.seq_rm(6, -1, -1));
        CHECK(kv.vmm_pool_mapped_bytes() == 0);
        std::printf("  [32L Q8_0 -np 8] reserved=%.2f MiB, idle=0.00 MiB, 1-slot=%.2f MiB, 2-slot(0&6)=%.2f MiB, after-release=0.00 MiB\n",
                kv.vmm_pool_reserved_bytes() / 1048576.0, mapped_1slot / 1048576.0, mapped_2slot / 1048576.0);
    }

    // Part 3: Multi-slab split on GPU (n_slabs >= 2 when total reservation > 1920 MiB)
    {
        std::unique_ptr<llama_model> big_model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_attn_model(*big_model, 32, 128, 4); // 2048 B/cell/layer -> 64 KiB/cell across 32L -> 8 streams * 4096 cells = 2048 MiB -> 2 slabs!
        llama_kv_cache kv(*big_model, false, big_model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                /*kv_size=*/4096, /*n_seq_max=*/8, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                llama_sj_kvarn_config(), false, false, gpu_dev);

        CHECK(kv.vmm_pool_on());
        CHECK(kv.vmm_pool_n_slabs() >= 2);
        CHECK(kv.vmm_pool_mapped_bytes() == 0);

        apply_tokens(kv, 0, 0, 64, 8);
        const size_t mapped_ms = kv.vmm_pool_mapped_bytes();
        CHECK(mapped_ms > 0);

        // Verify bit-exact write/read across layer 0 (slab 0) and layer 31 (slab 1)
        for (uint32_t il : { 0u, 31u }) {
            ggml_tensor * tk = kv.get_k_storage(il);
            const size_t rk = ggml_row_size(tk->type, tk->ne[0]);
            std::vector<uint8_t> pat(rk), got(rk);
            fill_pattern(pat, il, 0, 10, 77);
            ggml_backend_tensor_set(tk, pat.data(), 10ull * tk->nb[1], rk);
            ggml_backend_tensor_get(tk, got.data(), 10ull * tk->nb[1], rk);
            CHECK(got == pat);
        }

        CHECK(kv.seq_rm(0, -1, -1));
        CHECK(kv.vmm_pool_mapped_bytes() == 0);
        std::printf("  [32L F16 -np 8 multi-slab] slabs=%zu, reserved=%.2f MiB, 1-slot=%.2f MiB, idle=0.00 MiB\n",
                kv.vmm_pool_n_slabs(), kv.vmm_pool_reserved_bytes() / 1048576.0, mapped_ms / 1048576.0);
    }

    // Part 4: Indexer cache ("idx_" name_tag) stays excluded from VMM pool
    {
        llama_kv_cache kv_idx(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                /*kv_size=*/512, /*n_seq_max=*/4, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "idx_", 0, nullptr, 0,
                llama_sj_kvarn_config(), false, false, gpu_dev);
        CHECK(!kv_idx.vmm_pool_on());
    }

    set_env_var("LLAMA_KV_VMM_POOL", nullptr);
}

static void test_cuda_lazy_slot_state(ggml_backend_dev_t gpu_dev) {
    std::printf("[test] CUDA 0-MiB idle per-slot recurrent state (GDN+Conv -np 16, b1_undo, state I/O, state_clear, gdn_replay, r_all, sj_lazy)...\n");

    const uint32_t n_layer = 16;
    const uint32_t d_inner = 4096; // 32 heads * 128 -> s row = 4096 * 128 * 4 = 2.00 MiB/layer/slot
    const uint32_t d_state = 128;
    const uint32_t d_conv  = 4;
    const uint32_t n_slots = 16;
    const uint32_t n_rs    = 2;    // 3 planes per slot -> 6 MiB/layer/slot -> 96 MiB/slot -> 1,536 MiB for 16 slots

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    init_recr_model(*model, n_layer, d_inner, d_state, d_conv);

    set_env_var("LLAMA_SLOT_STATE_LAZY", "1");

    // Part 1: GDN + Conv -np 16 lazy slot state lifecycle + b1_undo + state_write/state_read + state_clear
    {
        llama_memory_recurrent recr(*model, /*no_alloc=*/false, GGML_TYPE_F32, GGML_TYPE_F32,
                /*offload=*/true, n_slots, n_slots, n_rs, /*gdn_replay_req=*/false, nullptr, gpu_dev);

        CHECK(recr.lazy_slot_state_on());
        CHECK(recr.lazy_mapped_bytes() == 0); // 0 MiB when all 16 slots are idle
        const size_t reserved = recr.lazy_reserved_bytes();
        CHECK(reserved >= (size_t(1500) << 20));

        // b1_undo_mark -> apply -> b1_undo must unmap back to 0 MiB; b1_save -> seq_rm -> b1_seek remaps cleanly
        {
            auto mctx = init_single_ubatch_ctx(recr, 0, 0, 1, n_slots);
            auto * mctx_r = dynamic_cast<llama_memory_recurrent_context *>(mctx.get());
            CHECK(mctx_r != nullptr);
            mctx_r->b1_undo_mark();
            CHECK(mctx_r->apply());
            mctx_r->b1_save();
            CHECK(recr.lazy_mapped_bytes() > 0);
            mctx_r->b1_undo();
            CHECK(recr.lazy_mapped_bytes() == 0);
            CHECK(mctx_r->b1_seek(0));
            CHECK(recr.lazy_mapped_bytes() > 0);
            recr.clear(true);
            CHECK(recr.lazy_mapped_bytes() == 0);
        }

        // Record fixed virtual base addresses (must stay immutable across map/unmap/remap for CUDA graph stability)
        std::vector<void *> s_addrs(n_layer), r_addrs(n_layer);
        for (uint32_t il = 0; il < n_layer; ++il) {
            s_addrs[il] = recr.s_l[il]->data;
            r_addrs[il] = recr.r_l[il]->data;
            CHECK(s_addrs[il] != nullptr);
            CHECK(r_addrs[il] != nullptr);
        }

        // Activate slot 0 -> only slot 0's pages map (~98 MiB vs ~1,538 MiB reserved)
        apply_tokens(recr, 0, 0, 1, n_slots);
        const size_t mapped_1 = recr.lazy_mapped_bytes();
        CHECK(mapped_1 > 0 && mapped_1 < reserved / 8);
        const int32_t cell0 = recr.cells[0].tail;
        CHECK(cell0 >= 0);

        // Write unique deterministic data to slot 0 across all 16 layers (s_l + r_l)
        const size_t s_row_bytes = recr.s_l[0]->nb[1];
        const size_t r_row_bytes = recr.r_l[0]->nb[1];
        std::vector<uint8_t> s_pat0(s_row_bytes), r_pat0(r_row_bytes), s_got(s_row_bytes), r_got(r_row_bytes);
        for (uint32_t il = 0; il < n_layer; ++il) {
            fill_pattern(s_pat0, il, 0, (uint32_t) cell0, 21);
            fill_pattern(r_pat0, il, 0, (uint32_t) cell0, 22);
            ggml_backend_tensor_set(recr.s_l[il], s_pat0.data(), (size_t) cell0 * s_row_bytes, s_row_bytes);
            ggml_backend_tensor_set(recr.r_l[il], r_pat0.data(), (size_t) cell0 * r_row_bytes, r_row_bytes);
        }

        // Activate slot 5 -> mapped grows; slot 0 stays bit-exact; write/read slot 5 bit-exact
        apply_tokens(recr, 5, 0, 1, n_slots);
        const size_t mapped_2 = recr.lazy_mapped_bytes();
        CHECK(mapped_2 > mapped_1);
        const int32_t cell5 = recr.cells[5].tail;
        CHECK(cell5 >= 0 && cell5 != cell0);

        std::vector<uint8_t> s_pat5(s_row_bytes), r_pat5(r_row_bytes);
        for (uint32_t il = 0; il < n_layer; ++il) {
            fill_pattern(s_pat5, il, 5, (uint32_t) cell5, 31);
            fill_pattern(r_pat5, il, 5, (uint32_t) cell5, 32);
            ggml_backend_tensor_set(recr.s_l[il], s_pat5.data(), (size_t) cell5 * s_row_bytes, s_row_bytes);
            ggml_backend_tensor_set(recr.r_l[il], r_pat5.data(), (size_t) cell5 * r_row_bytes, r_row_bytes);
        }
        for (uint32_t il = 0; il < n_layer; ++il) {
            fill_pattern(s_pat0, il, 0, (uint32_t) cell0, 21);
            ggml_backend_tensor_get(recr.s_l[il], s_got.data(), (size_t) cell0 * s_row_bytes, s_row_bytes);
            CHECK(s_got == s_pat0);
            fill_pattern(s_pat5, il, 5, (uint32_t) cell5, 31);
            ggml_backend_tensor_get(recr.s_l[il], s_got.data(), (size_t) cell5 * s_row_bytes, s_row_bytes);
            CHECK(s_got == s_pat5);
        }

        // State save slot 0 -> release slot 5 -> slot 0 stays bit-exact
        mem_io_writer writer;
        recr.state_write(writer, 0);
        CHECK(writer.n_bytes() > 0);

        CHECK(recr.seq_rm(5, -1, -1));
        const size_t mapped_after_rm5 = recr.lazy_mapped_bytes();
        CHECK(mapped_after_rm5 < mapped_2);
        for (uint32_t il = 0; il < n_layer; ++il) {
            fill_pattern(s_pat0, il, 0, (uint32_t) cell0, 21);
            ggml_backend_tensor_get(recr.s_l[il], s_got.data(), (size_t) cell0 * s_row_bytes, s_row_bytes);
            CHECK(s_got == s_pat0);
        }

        // Release slot 0 -> drops to 0 MiB -> state_read restores slot 0 bit-exact!
        CHECK(recr.seq_rm(0, -1, -1));
        CHECK(recr.lazy_mapped_bytes() == 0);

        mem_io_reader reader(writer.buf);
        recr.state_read(reader, 0);
        CHECK(recr.lazy_mapped_bytes() == mapped_1);
        const int32_t cell0_restored = recr.cells[0].tail;
        CHECK(cell0_restored >= 0);
        for (uint32_t il = 0; il < n_layer; ++il) {
            CHECK(recr.s_l[il]->data == s_addrs[il]);
            CHECK(recr.r_l[il]->data == r_addrs[il]);
            fill_pattern(s_pat0, il, 0, (uint32_t) cell0, 21);
            fill_pattern(r_pat0, il, 0, (uint32_t) cell0, 22);
            ggml_backend_tensor_get(recr.s_l[il], s_got.data(), (size_t) cell0_restored * s_row_bytes, s_row_bytes);
            ggml_backend_tensor_get(recr.r_l[il], r_got.data(), (size_t) cell0_restored * r_row_bytes, r_row_bytes);
            CHECK(s_got == s_pat0);
            CHECK(r_got == r_pat0);
        }

        // Trigger state_clear on truncated state_read (error path) -> must NOT fault on unmapped VMM pages
        recr.clear(true);
        CHECK(recr.lazy_mapped_bytes() == 0);
        {
            std::vector<uint8_t> truncated(writer.buf.begin(), writer.buf.begin() + std::min<size_t>(writer.buf.size() / 2, 1024));
            mem_io_reader bad_reader(truncated);
            bool threw = false;
            try {
                recr.state_read(bad_reader, 0);
            } catch (...) {
                threw = true;
            }
            CHECK(threw);
            CHECK(recr.lazy_mapped_bytes() == 0);
        }

        // Trigger truncated multi-cell whole-context (seq_id = -1) metadata restore -> must clean up all cells & stay at 0 MiB
        {
            apply_tokens(recr, 0, 0, 1, n_slots);
            apply_tokens(recr, 3, 0, 1, n_slots);
            mem_io_writer full_writer;
            recr.state_write(full_writer, -1);
            recr.clear(true);
            CHECK(recr.lazy_mapped_bytes() == 0);

            // Truncate inside cell metadata after cell 0 (2-cell metadata = 4 + 2*12 = 28 B -> 20 B cuts mid-metadata!)
            const size_t cut = std::min<size_t>(full_writer.buf.size() / 2, 20);
            std::vector<uint8_t> trunc_meta(full_writer.buf.begin(), full_writer.buf.begin() + cut);
            mem_io_reader bad_meta_reader(trunc_meta);
            bool threw = false;
            try {
                recr.state_read(bad_meta_reader, -1);
            } catch (...) {
                threw = true;
            }
            CHECK(threw);
            CHECK(recr.used == 0);
            CHECK(recr.lazy_mapped_bytes() == 0);
            for (uint32_t c = 0; c < n_slots; ++c) {
                CHECK(recr.cells[c].is_empty());
                CHECK(recr.cells[c].tail == -1);
            }
        }

        // Reactivate slot 0 -> verify exact virtual address stability and zero-filled fresh pages
        apply_tokens(recr, 0, 0, 1, n_slots);
        CHECK(recr.lazy_mapped_bytes() == mapped_1);
        const int32_t cell0_re = recr.cells[0].tail;
        CHECK(cell0_re == cell0);
        std::vector<uint8_t> zeros(s_row_bytes, 0);
        for (uint32_t il = 0; il < n_layer; ++il) {
            CHECK(recr.s_l[il]->data == s_addrs[il]);
            CHECK(recr.r_l[il]->data == r_addrs[il]);
            ggml_backend_tensor_get(recr.s_l[il], s_got.data(), (size_t) cell0_re * s_row_bytes, s_row_bytes);
            CHECK(s_got == zeros);
        }

        recr.clear(true);
        CHECK(recr.lazy_mapped_bytes() == 0);

        std::printf("  [16L GDN+Conv -np 16] reserved=%.2f MiB, idle=0.00 MiB, 1-slot=%.2f MiB, 2-slot=%.2f MiB, after-rm5=%.2f MiB, after-rm-all=0.00 MiB\n",
                reserved / 1048576.0, mapped_1 / 1048576.0, mapped_2 / 1048576.0, mapped_after_rm5 / 1048576.0);
    }

    // Part 2: gdn_replay (s_pair 2-slice tensor) lazy map/unmap
    {
        llama_memory_recurrent recr_rp(*model, /*no_alloc=*/false, GGML_TYPE_F32, GGML_TYPE_F32,
                /*offload=*/true, 8, 8, 2, /*gdn_replay_req=*/true, nullptr, gpu_dev);
        CHECK(recr_rp.lazy_slot_state_on());
        CHECK(recr_rp.lazy_mapped_bytes() == 0);
        apply_tokens(recr_rp, 0, 0, 1, 8);
        const size_t rp_1 = recr_rp.lazy_mapped_bytes();
        CHECK(rp_1 > 0 && rp_1 < recr_rp.lazy_reserved_bytes() / 2);
        CHECK(recr_rp.seq_rm(0, -1, -1));
        CHECK(recr_rp.lazy_mapped_bytes() == 0);
        std::printf("  [16L GDN replay -np 8] reserved=%.2f MiB, 1-slot=%.2f MiB, idle=0.00 MiB\n",
                recr_rp.lazy_reserved_bytes() / 1048576.0, rp_1 / 1048576.0);
    }

    // Part 3: r_all (LLAMA_INKLING2_CONV_GATHER=1, set in main() before first recurrent ctor) 3D shortconv lazy map/unmap
    {
        std::unique_ptr<llama_model> sc_model(llama_model_create(LLM_ARCH_INKLING2, llama_model_default_params()));
        init_shortconv_model(*sc_model, 16, 4096, 4);
        llama_memory_recurrent recr_sc(*sc_model, /*no_alloc=*/false, GGML_TYPE_F32, GGML_TYPE_F32,
                /*offload=*/true, 8, 8, 0, /*gdn_replay_req=*/false, nullptr, gpu_dev);
        CHECK(recr_sc.r_all != nullptr);
        CHECK(recr_sc.lazy_slot_state_on());
        CHECK(recr_sc.lazy_mapped_bytes() == 0);
        apply_tokens(recr_sc, 0, 0, 1, 8);
        CHECK(recr_sc.lazy_mapped_bytes() > 0);
        const int32_t c0 = recr_sc.cells[0].tail;
        for (uint32_t il : { 0u, 7u, 15u }) {
            const size_t r_sz = recr_sc.r_l[il]->nb[1];
            std::vector<uint8_t> rp(r_sz), rg(r_sz);
            fill_pattern(rp, il, 0, (uint32_t) c0, 55);
            ggml_backend_tensor_set(recr_sc.r_l[il], rp.data(), (size_t) c0 * r_sz, r_sz);
            ggml_backend_tensor_get(recr_sc.r_l[il], rg.data(), (size_t) c0 * r_sz, r_sz);
            CHECK(rg == rp);
        }
        CHECK(recr_sc.seq_rm(0, -1, -1));
        CHECK(recr_sc.lazy_mapped_bytes() == 0);
    }

    // Part 4: SJ-KVaRN multi-stream staging ring lazy VMM (sj_lazy_bufs)
    {
        std::unique_ptr<llama_model> sj_model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_attn_model(*sj_model, 8, 256, 2); // ne0 = 512 (% 512 == 0 -> kv_pad_safe)
        llama_sj_kvarn_config sj;
        sj.bits_k    = 4;
        sj.bits_v    = 4;
        sj.sink      = 128;
        sj.tail      = 128;
        sj.group     = 128;
        sj.n_ubatch  = 128;
        sj.body_type = GGML_TYPE_F32;

        llama_kv_cache kv_sj(*sj_model, false, sj_model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
                /*kv_size=*/2048, /*n_seq_max=*/8, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                nullptr, nullptr, nullptr, nullptr, "", 0, nullptr, 0,
                sj, false, false, gpu_dev);

        CHECK(kv_sj.sj_lazy_on());
        CHECK(kv_sj.sj_lazy_mapped_bytes() == 0);
        CHECK(kv_sj.sj_lazy_reserved_bytes() > 0);
        apply_tokens(kv_sj, 0, 0, 32, 8);
        const size_t sj_1 = kv_sj.sj_lazy_mapped_bytes();
        CHECK(sj_1 > 0 && sj_1 <= kv_sj.sj_lazy_reserved_bytes());
        // Deferred seq_cp(0 -> 2) -> clear(true) must cancel pending sc_info and reclaim to 0 MiB
        kv_sj.seq_cp(0, 2, -1, -1);
        kv_sj.clear(true);
        CHECK(kv_sj.sj_lazy_mapped_bytes() == 0);
        apply_tokens(kv_sj, 0, 0, 32, 8);
        CHECK(kv_sj.seq_rm(0, -1, -1));
        CHECK(kv_sj.sj_lazy_mapped_bytes() == 0);
        std::printf("  [8L SJ-KVaRN staging -np 8] reserved=%.2f MiB, 1-slot=%.2f MiB, idle=0.00 MiB\n",
                kv_sj.sj_lazy_reserved_bytes() / 1048576.0, sj_1 / 1048576.0);
    }

    set_env_var("LLAMA_SLOT_STATE_LAZY", nullptr);
}

int main() {
    // Enable 3D conv gather before any llama_memory_recurrent constructor caches the static env var
    // (only affects LLM_ARCH_INKLING2 / LLM_ARCH_INKLING2_LOOP; Qwen35 tests are unaffected).
    set_env_var("LLAMA_INKLING2_CONV_GATHER", "1");
    llama_backend_init();

    test_planner_cpu();
    test_cpu_fallback();

    ggml_backend_dev_t gpu_dev = find_vmm_gpu_dev();
    if (gpu_dev != nullptr) {
        std::printf("[info] running CUDA VMM tests on device %s\n", ggml_backend_dev_name(gpu_dev));
        test_cuda_vmm_kernel_bit_exact(gpu_dev);
        test_cuda_vmm_kv_pool(gpu_dev);
        test_cuda_lazy_slot_state(gpu_dev);
    } else {
        std::printf("[info] no CUDA VMM device available; skipping GPU VMM tests (CPU planner & fallback tests ran)\n");
    }

    llama_backend_free();

    if (n_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
