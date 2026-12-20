// Regression test for GPU Tail Speculative Draft-Ahead hybrid KV input mask handling:
// verifies that llm_graph_input_mem_hybrid::set_input() honors inp_attn->skip_kq_mask
// when self_attn_mask.raw is a GPU/non-host view (avoiding the host-buffer assert at
// llama-kv-cache.cpp:set_input_kq_mask), while still filling k_idxs/v_idxs/s_copy,
// and that llm_graph_input_mem_hybrid::can_reuse() gates on skip_kq_mask,
// mtp_ahead_active, and mtp_ahead_mask pointer identity.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-batch.h"
#include "../src/llama-cparams.h"
#include "../src/llama-graph.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model.h"
#include "test-kv-writer.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static const uint32_t k_vocab   = 64;
static const uint32_t k_head    = 64;
static const uint32_t k_layers  = 2;
static const uint32_t k_kv_size = 64;

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "test-mtp-draft-ahead-mask FAILED: %s\n", what);
        throw std::runtime_error(what);
    }
}

static void init_zero_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<uint8_t> zeros(ggml_nbytes(tensor), 0);
    ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
}

static llama_model * make_test_model() {
    gguf_context * meta = gguf_init_empty();
    {
        test_kv_writer ms(LLM_ARCH_LLAMA, meta);
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  k_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(4096));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            2 * k_head);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 k_layers);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        std::vector<std::string> tokens(k_vocab);
        for (uint32_t i = 0; i < k_vocab; ++i) {
            tokens[i] = "t_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokens);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, std::vector<float>(k_vocab, 0.0f));
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_init_from_user(meta, init_zero_tensor, nullptr, mp);
    gguf_free(meta);
    return model;
}

static const char * fake_dev_buft_name(ggml_backend_buffer_type_t) {
    return "FAKE_DEVICE";
}

static bool fake_dev_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

static void apply_contiguous_batch(
        const llama_model & model,
        llama_memory_i & mem,
        llama_pos pos_start,
        uint32_t n_tok) {
    llama_batch_ext be(
            /*n_tokens_max=*/   n_tok,
            /*n_embd_inp=*/     0,
            /*n_embd_inp_enc=*/ 0,
            /*n_seq_max=*/      1,
            /*mem=*/            &mem,
            /*n_vocab=*/        (llama_token) k_vocab,
            /*n_pos_per_embd=*/ model.hparams.n_pos_per_embd());
    for (uint32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = be.add_token(0);
        require(idx == (int32_t) i, "apply_contiguous_batch add_token");
        require(be.set_token_id(idx, (llama_token) ((pos_start + (llama_pos) i) % (k_vocab - 1) + 1)), "set_token_id");
        const llama_pos p = pos_start + (llama_pos) i;
        require(be.set_token_pos(idx, &p), "set_token_pos");
        require(be.set_output(idx, i == n_tok - 1), "set_output");
    }
    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    require(balloc.init(be, model.vocab, /*output_all=*/ false), "balloc.init consecutive check (Y == X + 1)");
    auto mctx = mem.init_batch(balloc, /*n_ubatch=*/ n_tok, /*embd_all=*/ false);
    require(mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "mem.init_batch");
    require(mctx->apply(), "mctx.apply");
}

// Regression test for multi-cycle DRAFT-AHEAD KV position consistency across mem_attn + empty mem_recr:
// Before the fix, ahead_commit_rows() updated mem_attn/mem_idx but left mem_recr stuck at the pre-cycle-1
// position X, so llama_memory_hybrid::seq_pos_max() = min(mem_attn, mem_recr) returned X on cycle 2 while
// the next batch started at Y = X + n_keep_catchup + 1, failing llama_batch_allocr::init() with Y != X + 1.
static void test_hybrid_idx_multi_cycle_commit(const llama_model & model) {
    llama_memory_hybrid_idx mem(
            model,
            /*no_alloc=*/       false,
            /*type_k=*/         GGML_TYPE_F16,
            /*type_v=*/         GGML_TYPE_F16,
            /*v_trans=*/        false,
            /*kv_size=*/        k_kv_size,
            /*n_swa=*/          0,
            /*swa_type=*/       LLAMA_SWA_TYPE_NONE,
            /*type_r=*/         GGML_TYPE_F32,
            /*type_s=*/         GGML_TYPE_F32,
            /*rs_size=*/        1,
            /*n_seq_max=*/      1,
            /*n_rs_seq=*/       1,
            /*gdn_replay_req=*/ false,
            /*offload=*/        false,
            /*unified=*/        false,
            /*filter_attn=*/    [](int32_t) { return true; },
            /*filter_recr=*/    [](int32_t) { return false; },
            /*filter_idx=*/     nullptr);

    // Prefill 6 tokens (positions 0..5).
    apply_contiguous_batch(model, mem, 0, 6);
    require(mem.seq_pos_max(0) == 5, "prefill seq_pos_max == 5");
    require(mem.get_mem_attn()->seq_pos_max(0) == 5, "prefill attn pos_max == 5");
    require(mem.get_mem_recr()->seq_pos_max(0) == 5, "prefill recr pos_max == 5");

    struct cycle_spec {
        int32_t n_draft;
        int32_t actual_accepted;
        int32_t n_cap;
    };
    const cycle_spec cycles[] = {
        { 1, 1, 1 }, // Cycle 1: n_draft=1, acc=1, keep_draft_row=false (exact X=5, Y=8 failure case)
        { 2, 1, 2 }, // Cycle 2: n_draft=2, acc=1, keep_draft_row=true + compaction + step i=1 decode
        { 3, 0, 3 }, // Cycle 3: n_draft=3, acc=0, keep_draft_row=true + compaction + step i=1,2 decode
        { 3, 3, 2 }, // Cycle 4: n_draft=3, acc=3 (full accept, no compaction) + step i=1 decode
        { 2, 0, 1 }, // Cycle 5: n_draft=2, acc=0, keep_draft_row=false
    };

    llama_pos base_pos = 6;
    for (const auto & cy : cycles) {
        const int32_t n_rows       = cy.n_draft + 2;
        const int32_t scratch_cell = (int32_t) base_pos + cy.n_draft + 1;
        const int32_t n_keep       = cy.actual_accepted + 1;
        const bool    keep_draft   = cy.n_cap >= 2;
        const int32_t total_commit = n_keep + (keep_draft ? 1 : 0);

        // 1. Draft-ahead launch: stage [base_pos .. scratch_cell], then immediately roll back CPU metadata.
        require(mem.ahead_can_stage(0, base_pos, n_rows), "ahead_can_stage before launch");
        apply_contiguous_batch(model, mem, base_pos, (uint32_t) n_rows);
        require(mem.seq_rm(0, base_pos, -1), "rollback after draft-ahead launch");
        require(mem.seq_pos_max(0) == base_pos - 1, "rollback restores hybrid seq_pos_max");
        require(mem.get_mem_recr()->seq_pos_max(0) == base_pos - 1, "rollback restores recr seq_pos_max");

        // 2. Draft-ahead HIT commit: advance mem_attn and mem_recr in lockstep.
        require(mem.ahead_commit_rows(0, base_pos, n_keep, scratch_cell, keep_draft, nullptr),
                "ahead_commit_rows succeeds");
        const llama_pos committed_end = base_pos + total_commit - 1;
        require(mem.seq_pos_max(0) == committed_end, "hybrid seq_pos_max matches committed_end");
        require(mem.get_mem_attn()->seq_pos_max(0) == committed_end, "attn seq_pos_max matches committed_end");
        require(mem.get_mem_recr()->seq_pos_max(0) == committed_end, "recr seq_pos_max matches committed_end");

        // 3. Follow-up draft steps i = 1..n_cap-1 when keep_draft_row == true.
        if (keep_draft) {
            for (int32_t step = 1; step < cy.n_cap; ++step) {
                const llama_pos step_pos = base_pos + n_keep + step;
                apply_contiguous_batch(model, mem, step_pos, 1);
                require(mem.seq_pos_max(0) == step_pos, "follow-up draft step advances seq_pos_max");
            }
        }

        // 4. Server post-draft trim (tools/server/server-context.cpp: ckpt.pos_max + 1 == base_pos + n_keep).
        const llama_pos next_base = base_pos + n_keep;
        require(mem.seq_rm(0, next_base, -1), "post-draft server trim");
        require(mem.seq_pos_max(0) == next_base - 1, "post-trim hybrid seq_pos_max == next_base - 1");
        require(mem.get_mem_attn()->seq_pos_max(0) == next_base - 1, "post-trim attn seq_pos_max");
        require(mem.get_mem_recr()->seq_pos_max(0) == next_base - 1, "post-trim recr seq_pos_max");

        base_pos = next_base;
    }

    // 5. Cold-start (base_pos == 0) commit on a fresh hybrid-idx memory.
    llama_memory_hybrid_idx mem_cold(
            model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, k_kv_size, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, 1, false, false, false,
            [](int32_t) { return true; }, [](int32_t) { return false; }, nullptr);
    require(mem_cold.ahead_can_stage(0, 0, 3), "cold ahead_can_stage at base_pos=0");
    apply_contiguous_batch(model, mem_cold, 0, 3);
    require(mem_cold.seq_rm(0, 0, -1), "cold rollback to empty");
    require(mem_cold.ahead_commit_rows(0, 0, 2, 2, false, nullptr), "cold commit at base_pos=0");
    require(mem_cold.seq_pos_max(0) == 1, "cold hybrid seq_pos_max == 1");
    require(mem_cold.get_mem_recr()->seq_pos_max(0) == 1, "cold recr seq_pos_max == 1");
    apply_contiguous_batch(model, mem_cold, 2, 2);
    require(mem_cold.seq_pos_max(0) == 3, "follow-up batch after cold commit");
}

static void test_donor_skip_host_isolation() {
    ggml_backend_t be_donor = ggml_backend_cpu_init();
    ggml_backend_t be_recip = ggml_backend_cpu_init();
    require(be_donor != nullptr && be_recip != nullptr, "cpu backends init");

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be_donor);
    require(ggml_backend_buft_is_host(buft), "cpu buft is host");

    auto make_simple_graph = [](ggml_context * & ctx, ggml_tensor * & inp, ggml_cgraph * & gf) {
        ctx = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
        require(ctx != nullptr, "graph ctx init");
        inp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
        ggml_set_input(inp);
        ggml_tensor * out = ggml_dup(ctx, inp);
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    };

    ggml_context * ctx_d = nullptr;
    ggml_tensor  * inp_d = nullptr;
    ggml_cgraph  * gf_d  = nullptr;
    make_simple_graph(ctx_d, inp_d, gf_d);

    ggml_context * ctx_r_shared = nullptr;
    ggml_tensor  * inp_r_shared = nullptr;
    ggml_cgraph  * gf_r_shared  = nullptr;
    make_simple_graph(ctx_r_shared, inp_r_shared, gf_r_shared);

    ggml_context * ctx_r_priv = nullptr;
    ggml_tensor  * inp_r_priv = nullptr;
    ggml_cgraph  * gf_r_priv  = nullptr;
    make_simple_graph(ctx_r_priv, inp_r_priv, gf_r_priv);

    ggml_backend_sched_t sched_d = ggml_backend_sched_new(&be_donor, &buft, 1, 64, false, true);
    require(sched_d != nullptr && ggml_backend_sched_reserve(sched_d, gf_d), "donor sched reserve");
    require(ggml_backend_sched_alloc_graph(sched_d, gf_d), "donor sched alloc");

    // 1. Default donor sharing (skip_host=false): host buffer is shared (writing recipient clobbers donor).
    ggml_backend_sched_t sched_r_shared = ggml_backend_sched_new(&be_recip, &buft, 1, 64, false, true);
    require(ggml_backend_sched_set_donor(sched_r_shared, sched_d), "set_donor default");
    require(ggml_backend_sched_reserve(sched_r_shared, gf_r_shared), "recip shared reserve");
    require(ggml_backend_sched_shares_host_buffer(sched_r_shared), "default donor shares host buffer");
    require(ggml_backend_sched_alloc_graph(sched_r_shared, gf_r_shared), "recip shared alloc");
    require(inp_d->data == inp_r_shared->data, "default donor aliases host input tensor memory");

    // 2. Draft-ahead isolation (skip_host=true): host compute buffer stays private, donor inputs untouched.
    ggml_backend_sched_t sched_r_priv = ggml_backend_sched_new(&be_recip, &buft, 1, 64, false, true);
    require(ggml_backend_sched_set_donor(sched_r_priv, sched_d), "set_donor skip_host");
    require(ggml_backend_sched_set_donor_skip_host(sched_r_priv, true), "set_donor_skip_host(true)");
    require(ggml_backend_sched_reserve(sched_r_priv, gf_r_priv), "recip priv reserve");
    require(!ggml_backend_sched_shares_host_buffer(sched_r_priv), "skip_host keeps host buffer private");
    require(ggml_backend_sched_alloc_graph(sched_r_priv, gf_r_priv), "recip priv alloc");
    require(inp_d->data != inp_r_priv->data, "skip_host gives recipient disjoint host input memory");

    auto * d_vals = (int32_t *) inp_d->data;
    auto * r_vals = (int32_t *) inp_r_priv->data;
    for (int i = 0; i < 16; ++i) {
        d_vals[i] = 1000 + i;
    }
    for (int i = 0; i < 16; ++i) {
        r_vals[i] = 9000 + i;
    }
    for (int i = 0; i < 16; ++i) {
        require(d_vals[i] == 1000 + i, "donor host input must survive recipient set_inputs write");
    }

    ggml_backend_sched_free(sched_r_priv);
    ggml_backend_sched_free(sched_r_shared);
    ggml_backend_sched_free(sched_d);
    ggml_free(ctx_r_priv);
    ggml_free(ctx_r_shared);
    ggml_free(ctx_d);
    ggml_backend_free(be_recip);
    ggml_backend_free(be_donor);
}

static void test_sampling_sync_before_set_inputs() {
    llama_sampler * chain_topk = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain_topk, llama_sampler_init_top_k(20));
    llm_graph_input_sampling inp_topk({ { 0, chain_topk } });
    require(!inp_topk.sync_before_set_inputs(), "top_k-only chain needs no host sync before set_inputs");

    inp_topk.row_inputs[0] = { nullptr, { 0, 1 } };
    require(inp_topk.sync_before_set_inputs(), "non-empty row_inputs requires host sync before set_inputs");

    llama_sampler * chain_dist = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain_dist, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(chain_dist, llama_sampler_init_dist(42));
    llm_graph_input_sampling inp_dist({ { 0, chain_dist } });
    require(inp_dist.sync_before_set_inputs(), "chain with dist backend_set_input requires host sync");

    llama_sampler_free(chain_dist);
    llama_sampler_free(chain_topk);
}

int main() {
    llama_backend_init();

    llama_model * model = make_test_model();
    require(model != nullptr, "make_test_model");

    {
    // Attention-only hybrid memory (matches NemoChonk MTP draft context: attention layers, 0 recurrent layers).
    llama_memory_hybrid mem(
            *model,
            /*no_alloc=*/       false,
            /*type_k=*/         GGML_TYPE_F16,
            /*type_v=*/         GGML_TYPE_F16,
            /*v_trans=*/        false,
            /*kv_size=*/        k_kv_size,
            /*n_swa=*/          0,
            /*swa_type=*/       LLAMA_SWA_TYPE_NONE,
            /*type_r=*/         GGML_TYPE_F32,
            /*type_s=*/         GGML_TYPE_F32,
            /*rs_size=*/        1,
            /*n_seq_max=*/      1,
            /*n_rs_seq=*/       1,
            /*gdn_replay_req=*/ false,
            /*offload=*/        false,
            /*unified=*/        false,
            /*filter_attn=*/    [](int32_t) { return true; },
            /*filter_recr=*/    [](int32_t) { return false; });

    const uint32_t n_tok = 4;
    llama_batch_ext batch_ext(
            /*n_tokens_max=*/   n_tok,
            /*n_embd_inp=*/     0,
            /*n_embd_inp_enc=*/ 0,
            /*n_seq_max=*/      1,
            /*mem=*/            &mem,
            /*n_vocab=*/        (llama_token) k_vocab,
            /*n_pos_per_embd=*/ model->hparams.n_pos_per_embd());
    for (uint32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = batch_ext.add_token(0);
        require(idx == (int32_t) i, "add_token");
        require(batch_ext.set_token_id(idx, (llama_token) (i + 1)), "set_token_id");
        const llama_pos p = (llama_pos) i;
        require(batch_ext.set_token_pos(idx, &p), "set_token_pos");
        require(batch_ext.set_output(idx, i == n_tok - 1), "set_output");
    }

    llama_batch_allocr balloc(model->hparams.n_pos_per_embd());
    require(balloc.init(batch_ext, model->vocab, /*output_all=*/ false), "balloc.init");

    auto mctx_base = mem.init_batch(balloc, /*n_ubatch=*/ n_tok, /*embd_all=*/ false);
    require(mctx_base != nullptr && mctx_base->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "mem.init_batch");
    require(mctx_base->apply(), "mctx.apply");

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_context *>(mctx_base.get());
    const llama_ubatch & ubatch = mctx_hyb->get_ubatch();
    const uint32_t n_kv = mctx_hyb->get_attn()->get_n_kv();
    require(n_kv >= n_tok, "n_kv >= n_tok");

    llama_cparams cparams = {};
    cparams.n_ctx         = k_kv_size;
    cparams.n_ctx_seq     = k_kv_size;
    cparams.n_batch       = n_tok;
    cparams.n_ubatch      = n_tok;
    cparams.n_seq_max     = 1;
    cparams.causal_attn   = true;
    cparams.flash_attn    = true;

    // Allocate host input tensors (k_idxs, v_idxs, s_copy, s_copy_main, host_mask) in a real CPU buffer.
    ggml_init_params gip = { ggml_tensor_overhead() * 16, nullptr, /*no_alloc=*/ true };
    ggml_context * gctx = ggml_init(gip);
    require(gctx != nullptr, "ggml_init host");

    ggml_tensor * t_k_idxs      = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tok);
    ggml_tensor * t_v_idxs      = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tok);
    ggml_tensor * t_s_copy      = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, mctx_hyb->get_recr()->get_n_rs());
    ggml_tensor * t_s_copy_main = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, ubatch.n_seqs);
    ggml_tensor * t_host_mask   = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv, n_tok);

    ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, ggml_backend_cpu_buffer_type());
    require(host_buf != nullptr && ggml_backend_buffer_is_host(host_buf), "alloc host_buf");

    // Create two non-host device mask tensors backed by a fake non-host buffer (is_host() == false).
    ggml_backend_buffer_type fake_dev_buft = {};
    fake_dev_buft.iface.get_name = fake_dev_buft_name;
    fake_dev_buft.iface.is_host  = fake_dev_buft_is_host;

    ggml_backend_buffer fake_dev_buf = {};
    fake_dev_buf.buft = &fake_dev_buft;

    ggml_init_params dip = { ggml_tensor_overhead() * 8, nullptr, /*no_alloc=*/ true };
    ggml_context * dctx = ggml_init(dip);
    require(dctx != nullptr, "ggml_init dev");

    std::vector<uint16_t> dev_mask_backing((size_t) n_kv * n_tok, 0x5A5Au);
    std::vector<uint16_t> dev_mask_alt_backing((size_t) n_kv * n_tok, 0x3C3Cu);

    ggml_tensor * dev_mask     = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, n_kv, n_tok);
    ggml_tensor * dev_mask_alt = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, n_kv, n_tok);
    dev_mask->buffer     = &fake_dev_buf;
    dev_mask->data       = dev_mask_backing.data();
    dev_mask_alt->buffer = &fake_dev_buf;
    dev_mask_alt->data   = dev_mask_alt_backing.data();

    ggml_tensor * dev_mask_view = ggml_view_2d(
            dctx, dev_mask, n_kv, n_tok, (size_t) n_kv * ggml_type_size(GGML_TYPE_F16), 0);
    // Simulate ggml_backend_view_init() during graph allocation, which attaches the view to its source's device buffer.
    dev_mask_view->buffer = dev_mask->buffer;
    require(dev_mask_view->buffer == &fake_dev_buf && !ggml_backend_buffer_is_host(dev_mask_view->buffer),
            "dev_mask_view must be non-host");

    // Assemble llm_graph_input_mem_hybrid exactly as nemochonk::graph_mtp does with LLAMA_MTP_DRAFT_AHEAD=1.
    auto inp_attn = std::make_unique<llm_graph_input_attn_kv>(model->hparams, cparams, mctx_hyb->get_attn());
    inp_attn->self_k_idxs          = t_k_idxs;
    inp_attn->self_v_idxs          = t_v_idxs;
    inp_attn->skip_kq_mask         = true;
    inp_attn->self_attn_mask.raw   = dev_mask_view;
    inp_attn->self_attn_mask.rows  = nullptr;
    inp_attn->tree1seq_live        = mctx_hyb->get_attn()->tree1seq_live(&ubatch);

    auto inp_rs = std::make_unique<llm_graph_input_rs>(mctx_hyb->get_recr());
    inp_rs->s_copy      = t_s_copy;
    inp_rs->s_copy_main = t_s_copy_main;
    inp_rs->head        = mctx_hyb->get_recr()->get_head();
    inp_rs->rs_z        = mctx_hyb->get_recr()->get_rs_z();
    inp_rs->snap_shift  = mctx_hyb->get_recr()->get_snap_shift();
    inp_rs->n_written   = mctx_hyb->get_recr()->get_n_written();
    inp_rs->n_older     = mctx_hyb->get_recr()->get_n_older();
    inp_rs->tree1seq_live   = mctx_hyb->get_recr()->tree1seq_live(&ubatch);
    inp_rs->tree1seq_n_cols = mctx_hyb->get_recr()->get_tree_n_cols(&ubatch);
    inp_rs->tree1seq_need_s = mctx_hyb->get_recr()->tree1seq_need_s_base(&ubatch);
    inp_rs->fast_verify     = mctx_hyb->get_recr()->get_fast_verify();

    llm_graph_input_mem_hybrid inp_hyb(cparams, std::move(inp_attn), std::move(inp_rs), mctx_hyb);

    // 1. Regression check for llama-kv-cache.cpp:set_input_kq_mask host-buffer assert:
    //    set_input() MUST skip set_input_attn_mask() when skip_kq_mask == true and leave the device mask untouched.
    inp_hyb.set_input(&ubatch);
    for (uint16_t v : dev_mask_backing) {
        require(v == 0x5A5Au, "device mask must stay untouched when skip_kq_mask=true");
    }
    const auto * k_idxs = (const int64_t *) t_k_idxs->data;
    const auto * v_idxs = (const int64_t *) t_v_idxs->data;
    for (uint32_t i = 0; i < n_tok; ++i) {
        require(k_idxs[i] == (int64_t) i, "k_idxs populated");
        require(v_idxs[i] == (int64_t) i, "v_idxs populated");
    }

    // 2. Graph reuse gating when skip_kq_mask == true:
    llm_graph_params gp = {};
    gp.model            = model;
    gp.hparams          = model->hparams;
    gp.cparams          = cparams;
    gp.ubatch           = ubatch;
    gp.mctx             = mctx_hyb;
    gp.mtp_ahead_active = true;
    gp.mtp_ahead_mask   = dev_mask;
    require(inp_hyb.can_reuse(gp), "can_reuse true for matching draft-ahead mask");

    gp.mtp_ahead_active = false;
    require(!inp_hyb.can_reuse(gp), "can_reuse false when mtp_ahead_active=false");

    gp.mtp_ahead_active = true;
    gp.mtp_ahead_mask   = nullptr;
    require(!inp_hyb.can_reuse(gp), "can_reuse false when mtp_ahead_mask=nullptr");

    gp.mtp_ahead_mask   = dev_mask_alt;
    require(!inp_hyb.can_reuse(gp), "can_reuse false when mtp_ahead_mask reallocated");

    // 3. Control check: normal host-mask path (skip_kq_mask == false) still fills host F16 causal mask
    //    and rejects reuse when mtp_ahead_active == true.
    inp_hyb.get_attn()->skip_kq_mask         = false;
    inp_hyb.get_attn()->self_attn_mask.raw   = t_host_mask;
    inp_hyb.get_attn()->self_attn_mask.rows  = nullptr;
    std::memset(t_host_mask->data, 0x77, ggml_nbytes(t_host_mask));

    inp_hyb.set_input(&ubatch);
    const auto * hm = (const uint16_t *) t_host_mask->data;
    for (uint32_t r = 0; r < n_tok; ++r) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            const uint16_t want = (c <= r) ? 0x0000u : 0xFC00u;
            require(hm[(size_t) r * n_kv + c] == want, "host F16 causal mask parity");
        }
    }

    gp.mtp_ahead_active = true;
    gp.mtp_ahead_mask   = dev_mask;
    require(!inp_hyb.can_reuse(gp), "host-mask graph must not reuse under mtp_ahead_active=true");

    gp.mtp_ahead_active = false;
    gp.mtp_ahead_mask   = nullptr;
    require(inp_hyb.can_reuse(gp), "host-mask graph reuses under mtp_ahead_active=false");

    ggml_free(dctx);
    ggml_backend_buffer_free(host_buf);
    ggml_free(gctx);
    }

    test_hybrid_idx_multi_cycle_commit(*model);
    test_donor_skip_host_isolation();
    test_sampling_sync_before_set_inputs();

    llama_model_free(model);
    llama_backend_free();

    std::printf("test-mtp-draft-ahead-mask: ALL PASSED\n");
    return 0;
}
