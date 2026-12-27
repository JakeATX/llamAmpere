#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class llama_memory_hybrid : public llama_memory_i {
public:
    llama_memory_hybrid(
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
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                     size_t kv_stream_stage_bytes = 0,
                     void * kv_stream_phase_arena = nullptr,
                     size_t kv_stream_maximum_pool_bytes = 0,
      llama_sj_kvarn_config    sj_kvarn = llama_sj_kvarn_config(),
         ggml_backend_dev_t   dev_override = nullptr);

    ~llama_memory_hybrid() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_full_single_seq() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    std::map<ggml_backend_buffer_type_t, size_t> kv_tier_unmapped_growth() const override;
    bool kv_tier_ub_headroom(
            ggml_backend_dev_t dev,
            uint32_t pending_tokens,
            const uint32_t * seq_pending,
            size_t n_seq_pending,
            size_t * full_stage1_out,
            size_t * min_headroom_out,
            bool   * stage1_active_out) const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    bool has_kv_stream_targets() const override;
    std::vector<llama_kv_stream_target> get_kv_stream_targets() const override;

    //
    // llama_memory_hybrid specific API
    //

    llama_kv_cache * get_mem_attn() const;
    llama_memory_recurrent * get_mem_recr() const;

    // TREE1SEQ: hybrid GDN + plain full-attention tree verify and commit (N1/N2)
    virtual const char * tree1seq_unsupported() const;
    virtual bool         tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols);
    virtual bool         tree1seq_armed(llama_seq_id seq) const;
    virtual void         tree1seq_check_batch(const llama_batch & batch);
    virtual bool         tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n);

    // [#240] SJ-KVaRN exact checkpoint suffix of a PARTIAL_ONLY state (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT)
    void state_write_sj_exact(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const;
    void state_read_sj_exact (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

private:
    const llama_hparams & hparams;

    const std::unique_ptr<llama_memory_recurrent> mem_recr; // before mem_attn, which looks at the memory left on the card
    const std::unique_ptr<llama_kv_cache> mem_attn;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(llama_memory_status status);

    // init full
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem, bool single_seq = false);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    bool update_needs_reserve() const override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    // TurboQuant: delegate to the KV cache context
    ggml_tensor * get_turbo_rot_forward() const override;
    ggml_tensor * get_turbo_rot_inverse() const override;
    ggml_tensor * get_turbo_innerq_scale_inv() const override;

    bool has_kv_stream_targets() const override;
    std::vector<llama_kv_stream_active_target> get_kv_stream_active_targets() const override;

    // [B1] layer-major prefill: both children
    bool b1_supported() const override;
    void b1_save() override;
    bool b1_seek(size_t i) override;
    std::vector<uint32_t> b1_ubatch_sizes() const override;

    bool tree1seq_live(const llama_ubatch * ubatch) const override;
    const void * get_lsa_ctx_key() const override { return ctx_attn ? ctx_attn->get_lsa_ctx_key() : nullptr; }

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;

    const llama_memory_status status;
};
