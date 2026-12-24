#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

// Resolve NemoChonk indexer K cache storage type from env (LLAMA_NANO_IDX_KV_TYPE takes precedence over legacy
// LLAMA_NC_IDX_TYPE). Valid values (case-insensitive): "f16", "q8_0", "q4_0". Default when unset/empty is unchanged:
// Q8_0 when indexer_head_size is divisible by QK8_0 (32), else F16.
inline ggml_type llama_nano_idx_kv_type_parse(
        const char * env_nano,
        const char * env_nc,
        uint32_t     indexer_head_size,
        bool       * invalid_env = nullptr,
        bool       * unaligned_fallback = nullptr) {
    if (invalid_env)        { *invalid_env        = false; }
    if (unaligned_fallback) { *unaligned_fallback = false; }

    const bool q8_ok = indexer_head_size > 0 && (indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0) == 0);
    const bool q4_ok = indexer_head_size > 0 && (indexer_head_size % ggml_blck_size(GGML_TYPE_Q4_0) == 0);
    const ggml_type def_type = q8_ok ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;

    const char * raw = (env_nano != nullptr && env_nano[0] != '\0') ? env_nano
                     : (env_nc   != nullptr && env_nc[0]   != '\0') ? env_nc : nullptr;
    if (raw == nullptr) {
        return def_type;
    }

    auto eq_ci = [](const char * a, const char * b) -> bool {
        while (*a != '\0' && *b != '\0') {
            const char ca = (*a >= 'A' && *a <= 'Z') ? (char) (*a - 'A' + 'a') : *a;
            if (ca != *b) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };

    if (eq_ci(raw, "f16")) {
        return GGML_TYPE_F16;
    }
    if (eq_ci(raw, "q8_0")) {
        if (!q8_ok) {
            if (unaligned_fallback) { *unaligned_fallback = true; }
            return GGML_TYPE_F16;
        }
        return GGML_TYPE_Q8_0;
    }
    if (eq_ci(raw, "q4_0")) {
        if (!q4_ok) {
            if (unaligned_fallback) { *unaligned_fallback = true; }
            return def_type;
        }
        return GGML_TYPE_Q4_0;
    }

    if (invalid_env) { *invalid_env = true; }
    return def_type;
}

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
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
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
      llama_sj_kvarn_config   sj_kvarn = llama_sj_kvarn_config(),
                   uint32_t   idx_ring_win = 512,
         ggml_backend_dev_t   dev_override = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    // fork (Q4ARCH-G4): prepare one already-split single-seq ubatch on the draft hybrid-idx memory
    llama_memory_context_ptr init_single_ubatch(const llama_ubatch & ubatch_in);

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_full_single_seq() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    const char * tree1seq_unsupported() const override;
    bool         tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) override;
    bool         tree1seq_armed(llama_seq_id seq) const override;
    void         tree1seq_check_batch(const llama_batch & batch) override;
    bool         tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) override;

    bool         ahead_can_stage(llama_seq_id seq_id, llama_pos base_pos, int32_t n_extra) const;
    bool         ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t n_keep_catchup,
            int32_t scratch_cell, bool keep_draft_row, llama_context * lctx);

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer
    llama_seq_id get_cow_write_failure() const { return cow_write_failure; }

    bool has_compact_pool() const { return compact_pool; }
    bool has_host_raw() const { return host_raw; }
    bool has_pool_q8() const { return pool_q8; }
    bool has_pool_q8_rot() const { return pool_q8_rot; }
    bool has_idx_ring() const { return idx_ring_rows > 0; }
    uint32_t get_idx_ring_rows() const { return idx_ring_rows; }
    uint32_t get_compact_capacity() const { return compact_capacity; }
    ggml_tensor * get_pool_storage(int32_t il) const;

    // Persistent device k-pool map tables (LLAMA_SELFCOMMIT=1 / LLAMA_Q4S_WIN=1, opt-in).
    int                get_selfcommit_mode() const { return selfcommit_mode; }
    bool               has_dev_kpool()       const { return dev_kpool_buffer != nullptr && dev_pool_cells != nullptr && dev_pool_idxs != nullptr && ggml_backend_buffer_get_base(dev_kpool_buffer.get()) != nullptr; }
    ggml_backend_dev_t get_dev_kpool_dev()   const { return dev_kpool_dev; }
    uint32_t           get_dev_kpool_cap()   const { return dev_kpool_cap; }
    ggml_tensor      * get_dev_pool_cells()  const { return dev_pool_cells; }
    ggml_tensor      * get_dev_pool_idxs()   const { return dev_pool_idxs; }
    uint64_t           get_kpool_reset_gen() const { return kpool_reset_gen; }
    uint32_t           get_kpool_seq_dirty_from(llama_seq_id s) const { return kpool_seq_dirty_from[s]; }
    void               kpool_seq_dirty_clear() { kpool_seq_dirty_from.fill(UINT32_MAX); }

    struct dev_kpool_sync_state;
    dev_kpool_sync_state & get_dev_kpool_sync();

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // fork (Q4ARCH-G4): attention sinks for a windowed MTP ring apply to both attention and indexer caches
    void set_swa_sink(uint32_t n);

    // fork (Q4ARCH-G4): true when the indexer cache is a sliding-window ring (n_swa > 0).
    // In a ring, SWA evictions remove cells between sinks and the window frontier; order-based grouping
    // would shift every surviving pool whenever the evicted count is not divisible by kpool, leaving old
    // pooled rows stale. Windowed mode uses origin-0 position-aligned pools (p0 % kpool == 0) instead,
    // which matches order mode before wrap and stays invariant under SWA eviction after wrap.
    bool is_kpool_windowed() const {
        return mem_idx != nullptr && mem_idx->get_n_swa() > 0 && mem_idx->get_swa_type() != LLAMA_SWA_TYPE_NONE;
    }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order && !is_kpool_windowed(); }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update(const llama_kv_cache::tree1seq_view * tv = nullptr);
    const kpool_layout & kpool_layout_get() const;
    uint64_t get_kpool_full_rebuilds() const { return kpool_full_rebuilds; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    llama_seq_id cow_write_failure = -1;
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // fork: raw rows remain available for arbitrary sequence edits and rollback.
    bool compact_pool = false;
    bool host_raw = false;
    bool pool_q8 = false;
    bool pool_q8_rot = false;
    uint32_t idx_ring_rows = 0;
    uint32_t compact_capacity = 0;
    std::vector<ggml_tensor *> pool_storage;
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> pool_buffers;

    int                     selfcommit_mode  = 0;
    ggml_backend_dev_t      dev_kpool_dev    = nullptr;
    uint32_t                dev_kpool_cap    = 0;
    ggml_context_ptr        dev_kpool_ctx;
    ggml_backend_buffer_ptr dev_kpool_buffer;
    ggml_tensor *           dev_pool_cells   = nullptr;
    ggml_tensor *           dev_pool_idxs    = nullptr;
    uint64_t                kpool_reset_gen     = 1;
    uint64_t                kpool_full_rebuilds = 0;
    std::array<uint32_t, LLAMA_MAX_SEQ> kpool_seq_dirty_from = [] {
        std::array<uint32_t, LLAMA_MAX_SEQ> a;
        a.fill(UINT32_MAX);
        return a;
    }();
    std::unique_ptr<dev_kpool_sync_state> dev_kpool_sync;

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    bool idx_ring_can_rm_seq(llama_seq_id s, llama_pos p0, llama_pos p1) const;
    bool idx_ring_can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    void idx_ring_drop_seq_layout(llama_seq_id seq_id);
    bool idx_ring_copy_seq_layout(llama_seq_id src, llama_seq_id dst, uint32_t strm_src, uint32_t strm_dst);
    void state_write_qsa_compact(llama_io_write_i & io, llama_seq_id seq_id,
            const std::vector<std::vector<uint32_t>> & saved_cells) const;
    void state_read_qsa_compact(llama_io_read_i & io, llama_seq_id seq_id,
            const llama_kv_cache::slot_info_vec_t & sinfos_attn);
    // [GH171] raw indexer keys of the newest cells of a PARTIAL_ONLY checkpoint (see state_write_idx_ring_tail)
    bool idx_ring_tail_section(llama_state_seq_flags flags) const;
    void state_write_idx_ring_tail(llama_io_write_i & io, llama_seq_id seq_id) const;
    void state_read_idx_ring_tail(llama_io_read_i & io, llama_seq_id seq_id);

    stale_pos_t mem_idx_stale = stale_pos_clean();
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;
        ggml_tensor * get_key_gate() const { return key_gate; }
        ggml_tensor * get_pooled() const { return pooled; }
        int64_t get_n_cells() const { return pooled->ne[1]; }
        ggml_backend_buffer_type_t get_pool_buffer_type() const {
            return ggml_backend_buffer_get_type(pooled->buffer);
        }
        ggml_backend_buffer_type_t get_raw_buffer_type() const {
            return ggml_backend_buffer_get_type(key_gate->view_src->buffer);
        }

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_tensor * compact = nullptr);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, bool single_seq = false);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    bool update_needs_reserve() const override;

    // [B1] layer-major prefill: the base views plus the indexer cache, and a copy of the k-pool state and layout per
    // ubatch (the memory's own layout is already the last ubatch's, so a seek only points at the copies)
    bool b1_supported() const override;
    void b1_save() override;
    bool b1_seek(size_t i) override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;
    bool has_compact_pool() const { return mem && mem->has_compact_pool(); }
    bool has_host_raw() const { return mem && mem->has_host_raw(); }
    bool has_pool_q8() const { return mem && mem->has_pool_q8(); }
    bool has_pool_q8_rot() const { return mem && mem->has_pool_q8_rot(); }
    bool has_dev_kpool() const { return mem && mem->has_dev_kpool(); }
    ggml_backend_dev_t get_dev_kpool_dev() const { return mem ? mem->get_dev_kpool_dev() : nullptr; }
    uint32_t get_dev_kpool_cap() const { return mem ? mem->get_dev_kpool_cap() : 0; }
    ggml_tensor * get_dev_pool_cells() const { return mem ? mem->get_dev_pool_cells() : nullptr; }
    ggml_tensor * get_dev_pool_idxs() const { return mem ? mem->get_dev_pool_idxs() : nullptr; }
    const int32_t * get_dev_kpool_host_cells() const;
    const int32_t * get_dev_kpool_host_idxs() const;
    uint32_t        get_dev_kpool_n_pool_real() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr, bool pad_neg1 = false) const;

    // Persistent device k-pool delta self-commit (LLAMA_SELFCOMMIT=1 / GGML_CUDA_SELFCOMMIT=1).
    void set_input_kpool_dev(ggml_backend_t backend, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                             ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                             const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr, bool pad_neg1 = false) const;

    // fork: no-output Qwen4exp MTP graphs need only the fresh pool writes. Requires the incremental layout.
    bool use_kpool_store_only() const;
    void set_input_kpool_store(ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                               const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, bool pad_neg1 = false) const;

private:
    void compact_pool_inputs(ggml_tensor * pool_cells, ggml_tensor * new_pool_rep, bool pad_neg1) const;

    void set_input_kpool_impl(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                             ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                             const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, bool incremental, bool pad_neg1 = false) const;

    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch, const llama_kv_cache::tree1seq_view * tv = nullptr);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();

    // [B1] per-ubatch copies, and the ones the current seek points at (null: the live state)
    std::vector<std::shared_ptr<kpool_state>> b1_st;
    std::vector<std::shared_ptr<llama_memory_hybrid_idx::kpool_layout>> b1_lay;
    const kpool_state * b1_st_cur = nullptr;
    const llama_memory_hybrid_idx::kpool_layout * b1_lay_cur = nullptr;
    const llama_memory_hybrid_idx::kpool_layout & kpool_lay_cur() const;
};
