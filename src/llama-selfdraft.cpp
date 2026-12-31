// self-draft rounds on a llama_context, see llama-selfdraft.h for the protocol. Nothing here runs before llama_selfdraft_init.

#include "llama-selfdraft.h"

#include "ggml-selfdraft.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <cstdlib>
#include <cstring>

static bool selfdraft_ends_with(const std::string & s, const char * suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

static bool selfdraft_target_spilled(const llama_model & model) {
    uint64_t host  = 0;
    uint64_t total = 0;
    for (const auto & [name, t] : model.tensors_by_name) {
        if (t->buffer == nullptr || t->view_src != nullptr) {
            continue;
        }
        total += ggml_nbytes(t);
        if (ggml_backend_buffer_is_host(t->buffer) && name.rfind("token_embd", 0) != 0) {
            host += ggml_nbytes(t);
        }
    }
    return llama_solo_target_spilled((int32_t) model.n_gpu_layers(), (int32_t) model.hparams.n_layer_all, host, total);
}

std::string llama_context::selfdraft_init(const llama_adapter_lora * adapter, int32_t n_draft_max, bool two_pass) {
    if (adapter == nullptr || adapter->model != &model) {
        return "the adapter was not loaded for this model";
    }
    const int32_t mask = adapter->selfdraft.mask_token_id;
    if (mask < 0) {
        return "the adapter has no self-draft metadata (adapter.selfdraft.mask_token_id)";
    }
    if (mask >= (int32_t) model.vocab.n_tokens()) {
        return format("mask token %d is outside the vocabulary of the target", mask);
    }
    if (n_draft_max < 1) {
        return "the draft length must be at least 1";
    }

    if (!memory || llm_arch_is_recurrent(model.graph_family()) || llm_arch_is_hybrid(model.graph_family()) ||
            dynamic_cast<llama_memory_recurrent *>(memory.get()) || dynamic_cast<llama_memory_hybrid *>(memory.get())) {
        return "recurrent and hybrid targets are not supported yet, Stage 2 support is required (Stage 1 covers pure attention models)";
    }
    if (const char * why = llama_tree1seq_unsupported(this)) {
        return why;
    }

    if (cparams.n_seq_max != 1) {
        return "it runs one sequence only (-np 1)";
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || !cparams.causal_attn || cparams.embeddings || cparams.mtp_chain || cparams.pipeline_parallel) {
        return "the context is not a plain causal text context on one device pipeline";
    }
    if (!loras->empty()) {
        return "other LoRA adapters are active, merge them into the target first";
    }
    if (!sampling.samplers.empty()) {
        return "backend samplers are attached to the context";
    }
    if (model.hparams.n_pos_per_embd() != 1 || model.hparams.use_alibi) {
        return "the target does not use plain one-dimensional positions";
    }
    if (d1) {
        return "the split output head keeps the logits off the card";
    }

    for (const auto & [name, lw] : adapter->ab_map) {
        const bool attn = selfdraft_ends_with(name, ".attn_q.weight") || selfdraft_ends_with(name, ".attn_k.weight") ||
            selfdraft_ends_with(name, ".attn_v.weight") || selfdraft_ends_with(name, ".attn_output.weight");
        if (!attn) {
            return format("the adapter changes '%s', only separate attention projections are supported", name.c_str());
        }
    }
    for (const auto & layer : model.layers) {
        if (layer.wqkv != nullptr) {
            return "the target has fused Q/K/V weights";
        }
    }

    const llama_solo_schedule sched_new = two_pass ? llama_solo_schedule::two_pass(n_draft_max) : llama_solo_schedule::one_pass(n_draft_max);
    const uint32_t n_rows = (uint32_t) sched_new.rows();
    if (cparams.n_batch < n_rows || cparams.n_ubatch < n_rows || cparams.n_outputs_max < n_rows) {
        return format("a round needs %u rows, but n_batch = %u, n_ubatch = %u, n_outputs_max = %u",
                n_rows, cparams.n_batch, cparams.n_ubatch, cparams.n_outputs_max);
    }

    if (selfdraft_target_spilled(model)) {
        const char * e = getenv("LLAMA_SELFDRAFT_ALLOW_SPILLED");
        if (e == nullptr || atoi(e) == 0) {
            return "part of the target runs on the CPU, where the extra rows cost more than they save (LLAMA_SELFDRAFT_ALLOW_SPILLED=1 overrides)";
        }
        LLAMA_LOG_WARN("%s: self-draft on a partly offloaded target (LLAMA_SELFDRAFT_ALLOW_SPILLED=1), expect it to be slower than plain decoding\n", __func__);
    }

    synchronize();
    selfdraft = {};
    selfdraft.adapter  = adapter;
    selfdraft.two_pass = two_pass;
    selfdraft.sched    = sched_new;

    // the mask rows are filled on the card
    if (sched) {
        ggml_backend_sched_set_input_copy_callback(sched.get(), sched_copy_mtp_inputs, this);
    }

    LLAMA_LOG_INFO("%s: self-draft %s: %d verify + %d draft rows, mask token %d, %zu LoRA weights, fast kernels %s\n", __func__,
            two_pass ? "two-pass" : "one-pass", sched_new.n_verify, sched_new.n_draft, mask, adapter->ab_map.size(),
            ggml_selfdraft_fast_enabled() ? "on" : "off");
    if (n_rows > LLAMA_SELFDRAFT_ROWS_DEFAULT) {
        LLAMA_LOG_WARN("%s: self-draft rounds of %u rows, above %d the verify kernels get slower\n", __func__, n_rows, LLAMA_SELFDRAFT_ROWS_DEFAULT);
    }
    return "";
}

void llama_context::selfdraft_free() {
    synchronize();
    selfdraft = {};
}

bool llama_context::selfdraft_takes(const llama_batch_ext & batch) const {
    const auto & toks = batch.tokens;
    if (selfdraft.two_pass || selfdraft.armed_seq < 0 || toks.empty() || (int32_t) toks.size() > selfdraft.sched.n_verify) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        const auto & t = toks[i];
        if (t.id < 0 || t.has_embd || t.has_state || t.embd_row >= 0 || t.state_row >= 0 || !t.output ||
                t.pos[0] != selfdraft.armed_pos + (llama_pos) i || t.seq_ids.size() != 1 || *t.seq_ids.begin() != selfdraft.armed_seq) {
            return false;
        }
    }
    return true;
}

void llama_context::selfdraft_read_ids(const ggml_tensor * t) {
    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), const_cast<ggml_tensor *>(t));
    GGML_ASSERT(backend != nullptr && t->type == GGML_TYPE_I32 && ggml_nelements(t) == selfdraft.cur.n_draft);

    if (selfdraft.ids == nullptr) {
        const size_t size = LLAMA_SELFDRAFT_ROWS_MAX*sizeof(int32_t);
        ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (buft != nullptr) {
            selfdraft.ids_buf.reset(ggml_backend_buft_alloc_buffer(buft, size));
        }
        if (!selfdraft.ids_buf) {
            selfdraft.ids_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size));
        }
        GGML_ASSERT(selfdraft.ids_buf);
        selfdraft.ids = (int32_t *) ggml_backend_buffer_get_base(selfdraft.ids_buf.get());
    }
    ggml_backend_tensor_get_async(backend, t, selfdraft.ids, 0, ggml_nbytes(t));
    selfdraft.last_host = false;
}

int llama_context::selfdraft_run(llama_seq_id seq, const llama_token * tokens, const llama_solo_layout & lay) {
    struct layout_scope {
        llama_solo_layout & cur;
        ~layout_scope() { cur = {}; }
    } scope { selfdraft.cur };

    llama_batch_ext ext(this);
    for (int32_t i = 0; i < lay.rows(); ++i) {
        const llama_pos pos = lay.base + i;
        const int32_t   idx = llama_batch_ext_add_token(&ext, seq, tokens[i]);
        if (idx < 0 || !llama_batch_ext_set_pos(&ext, idx, &pos) || !llama_batch_ext_set_output_logits(&ext, idx, true)) {
            return -1;
        }
    }

    selfdraft.cur       = lay;
    selfdraft.last_host = true;
    return decode(ext);
}

int llama_context::selfdraft_decode(const llama_batch_ext & batch) {
    const llama_seq_id seq  = selfdraft.armed_seq;
    const int32_t      n    = (int32_t) batch.tokens.size();

    llama_solo_layout lay;
    lay.adapter    = selfdraft.adapter;
    lay.n_verify   = selfdraft.sched.n_verify;
    lay.n_real     = n;
    lay.n_draft    = selfdraft.sched.n_draft;
    lay.base       = selfdraft.armed_pos;
    lay.mask_token = selfdraft.adapter->selfdraft.mask_token_id;

    selfdraft.armed_seq = -1;
    selfdraft.last      = {};

    if (lay.base + lay.rows() > (int32_t) cparams.n_ctx_seq) {
        return decode(batch); // the end of the context: an ordinary verify without new drafts
    }

    // one-shot tags that a second attempt needs again
    const auto phase       = next_decode_phase;
    const auto prompt_rows = next_prompt_rows;

    std::vector<llama_token> tokens(lay.rows(), lay.mask_token);
    for (int32_t i = 0; i < n; ++i) {
        tokens[i] = batch.tokens[i].id;
    }
    const int ret = selfdraft_run(seq, tokens.data(), lay);

    // the padding and the draft rows never stay in the cache
    if (!memory->seq_rm(seq, lay.base + (ret == 0 ? n : 0), -1)) {
        LLAMA_LOG_ERROR("%s: self-draft: the scratch rows could not be removed from the KV cache, turning it off\n", __func__);
        selfdraft_free();
        return -3;
    }
    if (ret == 0) {
        n_outputs = (uint32_t) n;
        std::fill(output_ids.begin() + n, output_ids.begin() + lay.rows(), -1);
        n_queued_tokens -= lay.rows() - n;
        selfdraft.last     = lay;
        selfdraft.last_seq = seq;
        return 0;
    }
    if (ret == 2) {
        return ret; // aborted by the caller
    }
    if (ret != 1) {
        LLAMA_LOG_WARN("%s: self-draft: the round failed (%d), turning it off\n", __func__, ret);
        selfdraft_free();
    }
    next_decode_phase = phase;
    next_prompt_rows  = prompt_rows;
    return decode(batch);
}

int32_t llama_context::selfdraft_draft(llama_seq_id seq, llama_token id_last, llama_pos pos0, llama_token * out, int32_t n_max) {
    if (selfdraft.adapter == nullptr || out == nullptr || pos0 < 0) {
        return -1;
    }
    const int32_t n_vocab = (int32_t) model.vocab.n_tokens();
    const int32_t mask    = selfdraft.adapter->selfdraft.mask_token_id;

    llama_solo_layout lay = selfdraft.last;
    llama_solo_slice  sl;

    if (selfdraft.two_pass) {
        lay            = {};
        lay.adapter    = selfdraft.adapter;
        lay.n_draft    = selfdraft.sched.n_draft;
        lay.base       = pos0;
        lay.mask_token = mask;
        if (n_max <= 0 || pos0 + lay.rows() > (int32_t) cparams.n_ctx_seq) {
            return 0;
        }
        std::vector<llama_token> tokens(lay.rows(), mask);
        tokens[0] = id_last;

        const int ret = selfdraft_run(seq, tokens.data(), lay);
        if (!memory->seq_rm(seq, pos0, -1)) {
            LLAMA_LOG_ERROR("%s: self-draft: the draft rows could not be removed from the KV cache, turning it off\n", __func__);
            selfdraft_free();
            return -1;
        }
        if (ret != 0) {
            return ret == 1 ? 0 : -1;
        }
        sl = { 1, std::min(n_max, lay.n_draft - 1) };
    } else {
        selfdraft.armed_seq = seq;
        selfdraft.armed_pos = pos0;
        if (!lay.active() || selfdraft.last_seq != seq) {
            return 0;
        }
        sl = llama_solo_next_drafts(lay.base, pos0, lay.n_real, lay.n_draft, std::min(n_max, selfdraft.sched.n_verify - 1));
        if (sl.count == 0) {
            return 0;
        }
    }

    synchronize();
    int32_t count = 0;
    for (; count < sl.count; ++count) {
        const int32_t row = sl.first + count;
        const int32_t id  = selfdraft.last_host ?
            ggml_selfdraft_argmax_row(logits.data + (size_t) (lay.n_verify + row)*n_vocab, n_vocab, mask) : selfdraft.ids[row];
        if (id < 0 || id >= n_vocab) {
            break;
        }
        out[count] = id;
    }
    return count;
}

//
// interface implementation
//

bool llama_adapter_selfdraft_info(const llama_adapter_lora * adapter, llama_selfdraft_info * info) {
    if (adapter == nullptr || info == nullptr || adapter->selfdraft.mask_token_id < 0) {
        return false;
    }
    info->mask_token_id = adapter->selfdraft.mask_token_id;
    info->width         = adapter->selfdraft.width;
    info->rank          = adapter->selfdraft.rank;
    info->alpha         = adapter->alpha;
    info->mode          = adapter->selfdraft.mode;
    return true;
}

int32_t llama_selfdraft_n_rows(int32_t n_draft_max, bool two_pass) {
    return (two_pass ? llama_solo_schedule::two_pass(n_draft_max) : llama_solo_schedule::one_pass(n_draft_max)).rows();
}

std::string llama_selfdraft_init(llama_context * ctx, const llama_adapter_lora * adapter, int32_t n_draft_max, bool two_pass) {
    return ctx ? ctx->selfdraft_init(adapter, n_draft_max, two_pass) : "no context";
}

void llama_selfdraft_free(llama_context * ctx) {
    if (ctx) {
        ctx->selfdraft_free();
    }
}

int32_t llama_selfdraft_draft(llama_context * ctx, llama_seq_id seq_id, llama_token id_last, llama_pos pos0, llama_token * out, int32_t n_max) {
    return ctx ? ctx->selfdraft_draft(seq_id, id_last, pos0, out, n_max) : -1;
}
