#include "llama-memory-hybrid.h"
#include "llama-hydra.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-lsa.h"
#include "llama-model.h"
#include "llama-vmm-pool.h"
#include "llama-context.h"

//
// llama_memory_hybrid
//

// The recurrent state is on the card by now, except in a dry run of the memory fit and with lazy slot states: then it is still to come.
static llama_sj_kvarn_config count_recurrent(llama_sj_kvarn_config cfg, const llama_memory_recurrent & recr, bool no_alloc) {
    if (cfg.enabled() && (no_alloc || llama_slot_state_lazy_enabled())) {
        for (const auto & [buft, bytes] : recr.memory_breakdown()) {
            if (!ggml_backend_buft_is_host(buft)) {
                cfg.beside[ggml_backend_buft_get_device(buft)] += bytes;
            }
        }
    }
    return cfg;
}

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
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
      llama_sj_kvarn_config    sj_kvarn,
         ggml_backend_dev_t   dev_override) :
    hparams(model.hparams),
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
    mem_attn(new llama_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        "",
        kv_stream_stage_bytes,
        kv_stream_phase_arena,
        kv_stream_maximum_pool_bytes,
        count_recurrent(std::move(sj_kvarn), *mem_recr, no_alloc),
        /*k_host_mapped=*/ false,
        /*is_indexer=*/ false,
        dev_override
    )) {}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();
        balloc.set_split_pos_grid(mem_attn->get_sj_kvarn_split_grid()); // [#197] full grid mode only

        // [TAG_GDN_REPLAY_SPLIT]
        auto rsplit = mem_recr->make_replay_split(balloc);

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // if the attention cache is unified, we can use non-sequential split;
                // for per-stream SJ-KVaRN, keep sequential ordering while allowing seq_id gaps (e.g. {1,3})
                const bool unified       = (mem_attn->get_n_stream() == 1);
                const bool allow_seq_gap = !unified && mem_attn->is_sj_kvarn_nonseq_ok();

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq    = mem_recr->n_rs_seq;
                const uint32_t n_keep_tail = std::max<uint32_t>(n_rs_seq > 0 ? n_rs_seq + 1 : 0, mem_recr->tree1seq_armed_cols());

                ubatch = balloc.split_equal(n_ubatch, !unified, n_keep_tail, rsplit.fn(),
                        rsplit.strict_fn(), rsplit.n_mixed_min(), rsplit.set_fn(), allow_seq_gap);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            rsplit.advance(ubatch, balloc.get_split_cut());

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        mem_attn->tree1seq_plan(ubatches, heads_attn); // TREE1SEQ: no-op unless armed

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_full_single_seq() {
    return std::make_unique<llama_memory_hybrid_context>(this, true);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    static const bool diag = [] { const char * e = getenv("LLAMA_GH171_DIAG"); return e && atoi(e) != 0; }();
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        if (diag) {
            LLAMA_LOG_WARN("%s: [GH171DIAG] recurrent refused seq %d [%d, %d) (recr pos %d..%d)\n", __func__, seq_id, p0, p1,
                    mem_recr->seq_pos_min(seq_id), mem_recr->seq_pos_max(seq_id));
        }
        return false;
    }
    if (!mem_attn->seq_rm(seq_id, p0, p1)) {
        if (diag) {
            LLAMA_LOG_WARN("%s: [GH171DIAG] attention refused seq %d [%d, %d) (attn pos %d..%d)\n", __func__, seq_id, p0, p1,
                    mem_attn->seq_pos_min(seq_id), mem_attn->seq_pos_max(seq_id));
        }
        return false;
    }
    return true;
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::kv_tier_unmapped_growth() const {
    return mem_attn ? mem_attn->kv_tier_unmapped_growth() : std::map<ggml_backend_buffer_type_t, size_t>{};
}

bool llama_memory_hybrid::kv_tier_ub_headroom(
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

bool llama_memory_hybrid::has_kv_stream_targets() const {
    return mem_attn->has_kv_stream_targets();
}

std::vector<llama_kv_stream_target> llama_memory_hybrid::get_kv_stream_targets() const {
    return mem_attn->get_kv_stream_targets();
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_hydra_read_dev_guard hydra_read_guard(mem_attn->is_hydra_active() ? seq_id : -1);
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_write(io, seq_id, flags);
    }
    mem_recr->state_write(io, seq_id, flags);
    state_write_sj_exact(io, seq_id, flags);
    // LSA index cache on SJ-KVaRN (opt-in LLAMA_LSA_IDX_CACHE=1): optional suffix, absent unless LSA wrote a valid layer
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 && mem_attn->is_sj_kvarn() && seq_id >= 0) {
        const llama_pos pmax = mem_attn->seq_pos_max(seq_id);
        if (pmax >= 0) {
            // LLAMA_LSA_MULTI=1: the side caches of this sequence's stream (no-op scope otherwise)
            llama_lsa_ctx_scope lsa_ctx(mem_attn.get());
            llama_lsa_stream_scope lsa_scope(std::max<int32_t>(0, llama_lsa_stream_of(seq_id))); // n_seq_max > 64 refused
            const auto ks = mem_attn->lsa_k_tensors();
            llama_lsa_idx_state_write(io, (int64_t) pmax + 1, ks.data(), ks.size());
        }
    }
}

void llama_memory_hybrid::state_write_sj_exact(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // [#240] SJ-KVaRN exact checkpoint: a suffix behind the recurrent state (see LLAMA_STATE_SEQ_FLAGS_SJ_EXACT)
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) && mem_attn->is_sj_kvarn()) {
        mem_attn->state_write_sj_ckpt(io, seq_id, (flags & LLAMA_STATE_SEQ_FLAGS_SJ_LAZY) != 0, flags >> 24);
    }
}

void llama_memory_hybrid::state_read_sj_exact(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // [#240] read the suffix when the blob has one: checkpoints saved without it (older builds, sidecar files of
    // v0.5.4) end with the recurrent state and load as before
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && io.n_left() > 0 && mem_attn->is_sj_kvarn()) {
        mem_attn->state_read_sj_ckpt(io, seq_id);
    }
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const bool read_attn = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0;

    if (read_attn) {
        mem_attn->state_read(io, seq_id, flags);
    }

    try {
        mem_recr->state_read(io, seq_id, flags);
        state_read_sj_exact(io, seq_id, flags);
        if (read_attn && io.n_left() >= 2*sizeof(uint32_t) && mem_attn->is_sj_kvarn()) {
            // LLAMA_LSA_MULTI=1 (n_seq_max > 64 refused); seq_id -1 (whole state) keeps stream 0 as before
            llama_lsa_ctx_scope lsa_ctx(mem_attn.get());
            llama_lsa_stream_scope lsa_scope(std::max<int32_t>(0, llama_lsa_stream_of(seq_id)));
            const auto ks = mem_attn->lsa_k_tensors();
            llama_lsa_idx_state_read(io, ks.data(), ks.size()); // LSA index cache suffix (see state_write)
        } else if (read_attn && mem_attn->is_sj_kvarn() && seq_id >= 0 && mem_attn->seq_pos_max(seq_id) >= 0) {
            llama_lsa_warn_restore_dense("the saved state has no LSA index suffix (saved with LSA off or an older build)", 0, 0);
        }
    } catch (...) {
        // the attention part is already restored - undo it
        if (read_attn) {
            mem_attn->state_clear(seq_id);
        }

        throw;
    }
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

const char * llama_memory_hybrid::tree1seq_unsupported() const {
    if (const char * why = mem_attn->tree1seq_unsupported()) {
        return why;
    }
    return mem_recr->tree1seq_unsupported();
}

bool llama_memory_hybrid::tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    if (parent == nullptr || n_cols <= 0) {
        mem_attn->tree1seq_disarm(seq);
        mem_recr->tree1seq_arm(seq, nullptr, 0);
        return false;
    }
    if (tree1seq_unsupported() != nullptr) {
        return false;
    }
    if (!mem_attn->tree1seq_arm(seq, parent, n_cols)) {
        return false;
    }
    if (!mem_recr->tree1seq_arm(seq, parent, n_cols)) {
        mem_attn->tree1seq_disarm(seq);
        return false;
    }
    return true;
}

bool llama_memory_hybrid::tree1seq_armed(llama_seq_id seq) const {
    return mem_attn->tree1seq_armed(seq) && mem_recr->tree1seq_armed(seq);
}

void llama_memory_hybrid::tree1seq_check_batch(const llama_batch & batch) {
    mem_attn->tree1seq_check_batch(batch);
}

bool llama_memory_hybrid::tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) {
    if (!mem_recr->tree1seq_commit(lctx, seq, path_cols, n)) {
        return false;
    }
    return mem_attn->tree1seq_commit(seq, path_cols, n, lctx);
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem, bool single_seq) :
    ctx_attn(single_seq ? mem->get_mem_attn()->init_full_single_seq() : mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

bool llama_memory_hybrid_context::update_needs_reserve() const {
    return (ctx_attn && ctx_attn->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_attn->update_needs_reserve()) ||
           (ctx_recr && ctx_recr->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_recr->update_needs_reserve());
}

bool llama_memory_hybrid_context::b1_supported() const {
    return status == LLAMA_MEMORY_STATUS_SUCCESS && !ubatches.empty() && ctx_attn && ctx_recr &&
           ctx_attn->b1_supported() && ctx_recr->b1_supported();
}

void llama_memory_hybrid_context::b1_save() {
    ctx_attn->b1_save();
    ctx_recr->b1_save();
}

bool llama_memory_hybrid_context::b1_seek(size_t i) {
    if (i >= ubatches.size() || !ctx_attn->b1_seek(i) || !ctx_recr->b1_seek(i)) {
        return false;
    }
    i_next = i;
    return true;
}

std::vector<uint32_t> llama_memory_hybrid_context::b1_ubatch_sizes() const {
    std::vector<uint32_t> res;
    res.reserve(ubatches.size());
    for (const auto & ub : ubatches) {
        res.push_back(ub.n_tokens);
    }
    return res;
}

bool llama_memory_hybrid_context::tree1seq_live(const llama_ubatch * ubatch) const {
    return (ctx_attn && ctx_attn->tree1seq_live(ubatch)) || (ctx_recr && ctx_recr->tree1seq_live(ubatch));
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

ggml_tensor * llama_memory_hybrid_context::get_turbo_rot_forward() const {
    return ctx_attn ? ctx_attn->get_turbo_rot_forward() : nullptr;
}

ggml_tensor * llama_memory_hybrid_context::get_turbo_rot_inverse() const {
    return ctx_attn ? ctx_attn->get_turbo_rot_inverse() : nullptr;
}

ggml_tensor * llama_memory_hybrid_context::get_turbo_innerq_scale_inv() const {
    return ctx_attn ? ctx_attn->get_turbo_innerq_scale_inv() : nullptr;
}

bool llama_memory_hybrid_context::has_kv_stream_targets() const {
    return ctx_attn ? ctx_attn->has_kv_stream_targets() : false;
}

std::vector<llama_kv_stream_active_target> llama_memory_hybrid_context::get_kv_stream_active_targets() const {
    return ctx_attn ? ctx_attn->get_kv_stream_active_targets() : std::vector<llama_kv_stream_active_target>{};
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
