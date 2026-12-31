#include "llama-memory-hybrid-iswa.h"
#include "llama-hydra.h"
#include "llama-verify-ragged.h"
#include "llama-io.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

//
// llama_memory_hybrid_iswa
//

llama_memory_hybrid_iswa::llama_memory_hybrid_iswa(
        const llama_model & model,
                      bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   swa_full,
                 uint32_t   kv_size,
                 uint32_t   n_ubatch,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   gdn_replay_req,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                     size_t kv_stream_stage_bytes,
                     void * kv_stream_phase_arena,
                     size_t kv_stream_maximum_pool_bytes,
      llama_sj_kvarn_config    sj_kvarn) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache_iswa(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        swa_full,
        unified,
        kv_size,
        n_seq_max,
        n_ubatch,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        kv_stream_stage_bytes,
        kv_stream_phase_arena,
        kv_stream_maximum_pool_bytes,
        sj_kvarn
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        gdn_replay_req,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )),
    ragged_arch((model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP) && !v_trans) {} // the loop graph = the inkling2 graph per visit; -fa off (v_trans) has no ragged attention

llama_memory_context_ptr llama_memory_hybrid_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch_max, bool embd_all) {
    const auto failed = [] { return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE); };
    // nullptr: the window cache has no cells for the drafts of the batch (llama_kv_draft_split)
    const auto split = [&](const uint32_t n_ubatch, const llama_kv_cache::drafts mode, uint32_t & no_room) -> llama_memory_context_ptr {
        balloc.split_reset();
        balloc.set_split_pos_grid(mem_attn->get_base()->get_sj_kvarn_split_grid()); // [#197] full grid mode only (INKKV)

        // [TAG_GDN_REPLAY_SPLIT]
        auto rsplit = mem_recr->make_replay_split(balloc);

        // INKKV v2 (several sequences): prompts get ubatches of their own (llama_kv_cache_iswa::inkkv_mix_compat)
        std::vector<uint32_t> inkkv_seq_n;
        const auto inkkv_compat = embd_all ? llama_batch_allocr::seq_compat_fn() : mem_attn->inkkv_mix_compat(balloc, inkkv_seq_n);
        const auto rcompat = rsplit.fn();
        llama_batch_allocr::seq_compat_fn compat = rcompat;
        if (inkkv_compat) {
            compat = rcompat ? llama_batch_allocr::seq_compat_fn([&](llama_seq_id a, llama_seq_id b) { return inkkv_compat(a, b) && rcompat(a, b); })
                             : inkkv_compat;
        }

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        // LLAMA_VERIFY_RAGGED: unequal verify widths of several streams in one ubatch (rows max 0 = off)
        // the graph side exists for Inkling 2 (models/inkling2.cpp) on the shift rollback layout (rs_max = the set's rows - 1)
        const bool rag_graph = ragged_arch && !mem_recr->rs_ring && !mem_recr->gdn_replay &&
                               (mem_recr->n_rs_seq == 0 || mem_recr->rs_shift_skip);
        balloc.set_split_ragged(mem_attn->get_base()->get_n_stream() == 1 || !rag_graph ? 0 : llama_verify_ragged_rows_max(),
                LLAMA_VERIFY_RAGGED_TOTAL_MAX);
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_base()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0, compat,
                        rsplit.strict_fn(), rsplit.n_mixed_min(), rsplit.set_fn());
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            rsplit.advance(ubatch, balloc.get_split_cut());
            if (ubatch.is_ragged()) {
                llama_verify_ragged_note(ubatch.data->seq_rows);
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }
        balloc.set_split_ragged(0, 0);

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            return failed();
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache (iswa version returns both base and swa slot infos)
        auto sinfos_base = mem_attn->get_base()->prepare(ubatches);
        if (sinfos_base.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention base ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        auto sinfos_swa = mem_attn->get_swa()->prepare(ubatches, mode);
        if (sinfos_swa.empty()) {
            no_room = mem_attn->get_swa()->drafts_no_room();
            if (no_room > 0) {
                return nullptr;
            }
            LLAMA_LOG_ERROR("%s: failed to prepare attention swa ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_kv_cache::slot_info_vec_t sinfos_swa_mid;
        if (auto * swa_mid = mem_attn->get_swa_mid()) {
            sinfos_swa_mid = swa_mid->prepare(ubatches, mode);
            if (sinfos_swa_mid.empty()) {
                no_room = swa_mid->drafts_no_room();
                if (no_room > 0) {
                    return nullptr;
                }
                LLAMA_LOG_ERROR("%s: failed to prepare attention swa_mid ubatches\n", __func__);
                return std::make_unique<llama_memory_hybrid_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
            }
        }

        return std::make_unique<llama_memory_hybrid_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches), std::move(sinfos_swa_mid));
    };

    auto res = draft_split.run(balloc.get_batch(), n_ubatch_max, split);
    return res ? std::move(res) : failed();
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_full() {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_full_single_seq() {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this, true);
}

llama_memory_context_ptr llama_memory_hybrid_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_iswa_context>(this, lctx, optimize);
}

bool llama_memory_hybrid_iswa::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid_iswa::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // INKKV: an SJ-KVaRN base can refuse the cut; ask it before the recurrent state is rolled back
    if (!mem_attn->get_base()->sj_kvarn_can_seq_rm(seq_id, p0, p1)) {
        return false;
    }
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid_iswa::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid_iswa::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_iswa::kv_tier_unmapped_growth() const {
    return mem_attn ? mem_attn->kv_tier_unmapped_growth() : std::map<ggml_backend_buffer_type_t, size_t>{};
}

bool llama_memory_hybrid_iswa::kv_tier_ub_headroom(
        ggml_backend_dev_t dev,
        uint32_t pending_tokens,
        const uint32_t * seq_pending,
        size_t n_seq_pending,
        size_t * full_stage1_out,
        size_t * min_headroom_out,
        bool   * stage1_active_out) const {
    if (mem_attn) {
        return mem_attn->kv_tier_ub_headroom(dev, pending_tokens, seq_pending, n_seq_pending, full_stage1_out, min_headroom_out, stage1_active_out);
    }
    return llama_memory_i::kv_tier_ub_headroom(dev, pending_tokens, seq_pending, n_seq_pending, full_stage1_out, min_headroom_out, stage1_active_out);
}

bool llama_memory_hybrid_iswa::has_kv_stream_targets() const {
    return mem_attn->has_kv_stream_targets();
}

std::vector<llama_kv_stream_target> llama_memory_hybrid_iswa::get_kv_stream_targets() const {
    return mem_attn->get_kv_stream_targets();
}

void llama_memory_hybrid_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_hydra_read_dev_guard hydra_read_guard(seq_id);
    llama_kv_cache * base = mem_attn->get_base();
    if (base->is_sj_kvarn()) {
        // INKKV: as llama_memory_hybrid: a partial state (server checkpoint) holds no full-attention cache, only the SWA
        // window and the recurrent state, then the [#240] SJ-KVaRN exact section as a suffix
        const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
        const llama_state_seq_flags f = flags & ~LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
        if (!partial) {
            base->state_write(io, seq_id, f);
        }
        mem_attn->get_swa()->state_write(io, seq_id, f);
        if (auto * swa_mid = mem_attn->get_swa_mid()) {
            swa_mid->state_write(io, seq_id, f);
        }
        mem_recr->state_write(io, seq_id, flags);
        if (partial && (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT)) {
            base->state_write_sj_ckpt(io, seq_id, (flags & LLAMA_STATE_SEQ_FLAGS_SJ_LAZY) != 0);
        }
        return;
    }
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    auto clear_attn = [&](bool include_base) {
        if (include_base) {
            mem_attn->get_base()->state_clear(seq_id);
        }
        mem_attn->get_swa()->state_clear(seq_id);
        if (auto * swa_mid = mem_attn->get_swa_mid()) {
            swa_mid->state_clear(seq_id);
        }
    };
    auto clear_recr = [&]() {
        if (seq_id == -1) {
            mem_recr->clear(true);
        } else {
            mem_recr->seq_rm(seq_id, -1, -1);
        }
    };

    llama_kv_cache * base = mem_attn->get_base();
    if (base->is_sj_kvarn()) {
        const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
        const llama_state_seq_flags f = flags & ~LLAMA_STATE_SEQ_FLAGS_SJ_EXACT;
        if (!partial) {
            base->state_read(io, seq_id, f);
        }
        try {
            mem_attn->get_swa()->state_read(io, seq_id, f);
            if (auto * swa_mid = mem_attn->get_swa_mid()) {
                swa_mid->state_read(io, seq_id, f);
            }
            mem_recr->state_read(io, seq_id, flags);
            if (partial && io.n_left() > 0) {
                base->state_read_sj_ckpt(io, seq_id); // checkpoints without the suffix end with the recurrent state
            }
        } catch (...) {
            clear_recr();
            clear_attn(/*include_base=*/!partial);
            throw;
        }
        return;
    }
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
    mem_attn->state_read(io, seq_id, flags);
    try {
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        clear_attn(/*include_base=*/!partial);
        throw;
    }
}

llama_kv_cache_iswa * llama_memory_hybrid_iswa::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid_iswa::get_mem_recr() const {
    return mem_recr.get();
}

//
// llama_memory_hybrid_iswa_context
//

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(llama_memory_hybrid_iswa * mem, bool single_seq) :
    ctx_attn(single_seq ? mem->get_mem_attn()->init_full_single_seq() : mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
        llama_memory_hybrid_iswa * mem,
                   llama_context * lctx,
                            bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_iswa_context::llama_memory_hybrid_iswa_context(
           llama_memory_hybrid_iswa * mem,
                    slot_info_vec_t   sinfos_base,
                    slot_info_vec_t   sinfos_swa,
          std::vector<llama_ubatch>   ubatches,
                    slot_info_vec_t   sinfos_swa_mid) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_iswa_context(mem->get_mem_attn(), std::move(sinfos_base), std::move(sinfos_swa), this->ubatches, std::move(sinfos_swa_mid))),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

bool llama_memory_hybrid_iswa_context::update_needs_reserve() const {
    return (ctx_attn && ctx_attn->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_attn->update_needs_reserve()) ||
           (ctx_recr && ctx_recr->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_recr->update_needs_reserve());
}

llama_memory_status llama_memory_hybrid_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

bool llama_memory_hybrid_iswa_context::has_kv_stream_targets() const {
    return ctx_attn ? ctx_attn->has_kv_stream_targets() : false;
}

std::vector<llama_kv_stream_active_target> llama_memory_hybrid_iswa_context::get_kv_stream_active_targets() const {
    return ctx_attn ? ctx_attn->get_kv_stream_active_targets() : std::vector<llama_kv_stream_active_target>{};
}

const llama_kv_cache_iswa_context * llama_memory_hybrid_iswa_context::get_attn() const {
    return static_cast<const llama_kv_cache_iswa_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_iswa_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}

bool llama_memory_hybrid_iswa_context::ink_b1_supported() const {
    return status == LLAMA_MEMORY_STATUS_SUCCESS && ubatches.size() >= 2 && ctx_attn && ctx_recr &&
           get_attn()->ink_b1_supported() && ctx_recr->b1_supported();
}

void llama_memory_hybrid_iswa_context::ink_b1_save() {
    static_cast<llama_kv_cache_iswa_context *>(ctx_attn.get())->ink_b1_save();
    ctx_recr->b1_save();
}

bool llama_memory_hybrid_iswa_context::ink_b1_undo_mark() {
    if (!static_cast<llama_kv_cache_iswa_context *>(ctx_attn.get())->ink_b1_undo_mark()) {
        return false;
    }
    static_cast<llama_memory_recurrent_context *>(ctx_recr.get())->b1_undo_mark();
    return true;
}

void llama_memory_hybrid_iswa_context::ink_b1_undo() {
    static_cast<llama_kv_cache_iswa_context *>(ctx_attn.get())->ink_b1_undo();
    static_cast<llama_memory_recurrent_context *>(ctx_recr.get())->b1_undo();
}

bool llama_memory_hybrid_iswa_context::ink_b1_seek(size_t i) {
    if (i >= ubatches.size() || !static_cast<llama_kv_cache_iswa_context *>(ctx_attn.get())->ink_b1_seek(i) ||
            !ctx_recr->b1_seek(i)) {
        return false;
    }
    i_next = i;
    return true;
}
