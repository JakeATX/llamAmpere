#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-kv-tier.h"
#include "llama-memory.h"
#include "ggml-gpu-mask.h"
#include "ggml-pos-mask.h"

#include <algorithm>
#include <unordered_map>
#include <map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;
struct llama_sj_kvarn_rows;

// INKKV candidate A: LLAMA_INKKV_KUNROT=1 stores SJ-KVaRN K un-rotated (V rotated) on a q8_0 staging ring
bool llama_inkkv_kunrot_switch();
bool llama_inkkv_kunrot_tq6_ring(); // LLAMA_INKKV_KUNROT=2: keep the TQ6 ring, K coded raw (no WHT)

// Auto-asymmetric turbo-K upgrade decision (see llama-kv-cache.cpp for the
// full rationale: high-GQA-ratio models amplify turbo K's quantization
// error, so symmetric turbo K+V gets K upgraded to q8_0). Exposed so
// llama-context.cpp's block KV streaming page-geometry pre-scan can size
// its bootstrap allocation off the same effective K type the llama_kv_cache
// constructor will actually use, instead of the raw requested type - the
// two must never diverge or the streaming runtime's bootstrap pool ends up
// sized for the wrong page geometry.
ggml_type llama_kv_cache_resolve_stream_type_k(
        const llama_model & model, const llama_hparams & hparams,
        ggml_type type_k, ggml_type type_v);

// Layer-adaptive per-layer KV precision override (TURBO_LAYER_ADAPTIVE env
// var - see llama-kv-cache.cpp for the mode legend). Exposed, like the
// resolver above, so llama-context.cpp's block KV streaming pre-scan can
// detect ahead of time whether a model will actually get non-uniform
// per-layer KV types: the streamed page pool has one page size and one
// buffer type for the whole arena, so mixed q8_0/turbo2/turbo4 layers would
// otherwise pack differently-shaped rows into pages sized for a layer that
// isn't theirs.
int llama_kv_cache_turbo_layer_adaptive_mode(ggml_type type_v, uint32_t n_layer);

ggml_type llama_kv_cache_turbo_layer_adaptive_type_k(
        int mode, ggml_type type_k, ggml_type type_v, uint32_t il, uint32_t n_layer);
ggml_type llama_kv_cache_turbo_layer_adaptive_type_v(
        int mode, ggml_type type_k, ggml_type type_v, uint32_t il, uint32_t n_layer);

//
// llama_kv_cache
//

// [#240] SJ-KVaRN exact checkpoint section (llama_kv_cache::state_write_sj_ckpt): header magic, trailer magic
static constexpr uint32_t LLAMA_SJ_KVARN_CKPT_MAGIC     = 0x4b434a53u; // "SJCK"
static constexpr uint32_t LLAMA_SJ_KVARN_CKPT_END_MAGIC = 0x45434a53u; // "SJCE"
static constexpr uint32_t LLAMA_SJ_KVARN_CKPT_CARRY_MAGIC = 0x434c4a53u; // "SJLC": rows for the LSA block means, in front of the section
// [GH171] trailer of the indexer ring tail section that may follow it: u32 section bytes, u32 magic "QIRE"
static constexpr uint32_t LLAMA_IDX_RING_TAIL_END_MAGIC = 0x45524951u;

// [PPIMPL] LLAMA_KQ_MASK_DEVICE: deferred sequence-prefix masks (llama-kv-cache.cpp)
bool llama_kq_mask_device_enabled();
bool llama_nk_dev_mask_enabled();
bool llama_nk_dev_mask_check_enabled();
// TREELITE-b: masks whose fill must stay on the host until the list is cleared (n = 0): a leaf ubatch patches single
// entries after the fill, which a deferred device fill would overwrite. Per thread, at most 4 tensors.
void llama_kq_mask_defer_block(const ggml_tensor * const * masks, size_t n);
bool llama_kq_mask_deferred_set(const ggml_tensor * t, int64_t n_kv, std::vector<int32_t> && n_visible,
                                const char * tag = "kq", bool has_host_ref = false);
bool llama_kq_mask_deferred_get(const ggml_tensor * t, std::vector<int32_t> & n_visible, int64_t * n_kv,
                                const char ** tag = nullptr, bool * has_host_ref = nullptr);
void llama_kq_mask_deferred_fill_host(const ggml_tensor * t);

// [NANO-GPU-MASK] LLAMA_NANO_GPU_MASK=1 / GGML_CUDA_GPU_MASK=1: generalized F16/F32 causal + SWA
// deferred GPU mask intervals (llama-kv-cache.cpp). Off by default.
bool llama_gpu_mask_deferred_set(const ggml_tensor * t, int64_t n_kv, std::vector<ggml_gpu_mask_row> && rows,
                                 const char * tag = "gpu_mask", bool has_host_ref = false);
bool llama_gpu_mask_deferred_get(const ggml_tensor * t, std::vector<ggml_gpu_mask_row> & rows, int64_t * n_kv,
                                 const char ** tag = nullptr, bool * has_host_ref = nullptr);
void llama_gpu_mask_deferred_fill_host(const ggml_tensor * t);
void llama_gpu_mask_deferred_drop(const ggml_tensor * t);
// deferred rows may exist: the env opt-in, or a self-draft mask was deferred in this process
bool llama_gpu_mask_in_use();

// LLAMA_KQ_POSMASK (default off): deferred position-compare masks (llama-kv-cache.cpp, ggml-pos-mask.h)
bool llama_pos_mask_deferred_get(const ggml_tensor * t, ggml_pos_mask_params & p, std::vector<int32_t> & desc);
void llama_pos_mask_deferred_fill_host(const ggml_tensor * t);
void llama_pos_mask_deferred_drop(const ggml_tensor * t);

// [RADIX-PFX] read end of the single-sequence state reads on this thread: cells at positions >= it are not placed
// (<= 0 = the whole state, the default). Set only around llama_state_seq_set_data_upto.
llama_pos llama_kv_state_read_pos_end();
struct llama_kv_state_read_pos_end_scope {
    explicit llama_kv_state_read_pos_end_scope(llama_pos pos_end);
    ~llama_kv_state_read_pos_end_scope();
    llama_pos prev;
};

// SJKV128: head-pair storage of 128-wide K/V heads in SJ-KVaRN caches (LLAMA_SJKV_PAIR128=0 = off)
bool llama_sj_kvarn_pair128_enabled();

// KVROT: set (RAII) while llama_model::create_memory builds the caches of a drafter context (MTP / DFlash / EAGLE3).
// The KV rotation default skips those caches: a drafter cache cannot change the verified output, so rotating it
// only costs a Hadamard per draft step (8dense gate: no acceptance gain). Per-side overrides still apply.
struct llama_kv_rot_drafter_scope {
    explicit llama_kv_rot_drafter_scope(bool on);
    ~llama_kv_rot_drafter_scope();
    llama_kv_rot_drafter_scope(const llama_kv_rot_drafter_scope &) = delete;
    llama_kv_rot_drafter_scope & operator=(const llama_kv_rot_drafter_scope &) = delete;
    bool prev;
};

// DRAFTLSA: set (RAII) while llama_model::create_memory builds the caches of a drafter context (llama_cparams::no_lsa).
// Their layers count as unmapped for LSA: no resident pools, J3 prefetch, KV-tier LSA strips or adaptive keep state.
struct llama_kv_lsa_off_scope {
    explicit llama_kv_lsa_off_scope(bool on);
    ~llama_kv_lsa_off_scope();
    llama_kv_lsa_off_scope(const llama_kv_lsa_off_scope &) = delete;
    llama_kv_lsa_off_scope & operator=(const llama_kv_lsa_off_scope &) = delete;
    bool prev;
};

// upstream #32309: a cell shared by several sequences may be reused once it is SWA-masked for all of them
// (default on; LLAMA_KV_SWA_SHARED_REUSE=0 restores the old single-owner rule)
bool llama_kv_swa_shared_reuse_enabled();

// [NCGROUP] a non-causal multi-stream batch (the DFlash drafter's noise blocks of several slots) packs whole
// sequences of equal width into one ubatch instead of one ubatch per sequence. On by default for DFlash drafters;
// LLAMA_NC_SEQ_GROUP=0 restores split_seq.
bool llama_nc_seq_group_on(const llama_model & model);

// Default-ON context length threshold (tokens) for Linux elastic VMM KV on dense/long-context caches.
// Keeps Windows WDDM opt-in unless LLAMA_ELASTIC_KV=1 is explicitly set; LLAMA_ELASTIC_KV=0 disables everywhere.
static constexpr uint32_t LLAMA_ELASTIC_KV_AUTO_CTX_THRESHOLD = 65536u;
static constexpr uint32_t LLAMA_ELASTIC_KV_DENSE_BOOT_TOKENS  = 32768u;

// The card rule of every elastic KV path (record body, shared pool, plain cache, MoE indexer). LLAMA_ELASTIC_KV=0 stops
// all of them. On more than one card they also need the user's own LLAMA_ELASTIC_KV_MGPU=1: LLAMA_ELASTIC_KV=1 alone is
// not enough, because card presets set it. true does not turn a path on, its own conditions still apply.
static inline bool llama_elastic_kv_cards_ok(size_t n_devices, const char * elastic_env, bool mgpu_opt_in) {
    if (elastic_env != nullptr && elastic_env[0] != '\0' && std::atoi(elastic_env) == 0) {
        return false;
    }
    return n_devices <= 1 || mgpu_opt_in;
}

static inline bool llama_elastic_kv_step_explicit(const char * lend_step_env, const char * elastic_step_env) {
    return (lend_step_env != nullptr && lend_step_env[0] != '\0') ||
           (elastic_step_env != nullptr && elastic_step_env[0] != '\0');
}

static inline uint32_t llama_elastic_kv_boot_pos_from(
        uint32_t step_pos,
        bool     step_explicit,
        bool     kv_lend_active,
        uint32_t kv_size) {
    const uint32_t want = (!kv_lend_active && !step_explicit)
            ? std::max<uint32_t>(step_pos, LLAMA_ELASTIC_KV_DENSE_BOOT_TOKENS)
            : step_pos;
    return kv_size > 0 ? std::min<uint32_t>(kv_size, want) : want;
}

static inline bool llama_elastic_kv_auto_enabled_from(
        const char * env_val,
        bool         defaults_legacy,
        bool         is_windows,
        bool         vmm_pool_on,
        bool         kv_lend_req,
        uint32_t     kv_size) {
    (void) defaults_legacy;
    (void) is_windows;
    (void) kv_size;
    if (env_val != nullptr && env_val[0] != '\0') {
        return std::atoi(env_val) != 0;
    }
    if (vmm_pool_on || kv_lend_req) {
        return true;
    }
    // New automatic elastic paths (>64K dense / plain / multi-GPU) remain opt-in (LLAMA_ELASTIC_KV=1)
    // until full VRAM ledger accounting and shift/reuse parity are wired.
    return false;
}

static inline bool llama_elastic_plain_kv_enabled_from(
        const char * env_val,
        bool         defaults_legacy,
        bool         is_windows,
        uint32_t     kv_size,
        uint32_t     step_pos) {
    (void) defaults_legacy;
    (void) is_windows;
    if (kv_size <= step_pos) {
        return false;
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        return std::atoi(env_val) != 0;
    }
    // Plain contiguous q8_0/f16 elastic KV is opt-in (LLAMA_ELASTIC_KV=1) by default.
    return false;
}

class llama_kv_cache : public llama_memory_i {
public:
    bool nc_seq_group_on() const { return llama_nc_seq_group_on(model); } // [NCGROUP]

    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        void clear() {
            ssrc.clear();
            sdst.clear();
            n_cells.clear();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
        std::vector<uint32_t> n_cells;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());
            GGML_ASSERT(!ragged && "ragged slot: use size_s() / off_s()");

            return idxs[0].size();
        }

        // LLAMA_VERIFY_RAGGED: the streams hold different row counts (ubatch rows stream-major). Equal slots: the
        // helpers below give size() and s*size(), the same values the equal-only code used.
        bool ragged = false;

        size_t size_s(size_t s) const {
            return ragged ? idxs[s].size() : size();
        }

        size_t off_s(size_t s) const {
            if (!ragged) {
                return s*size();
            }
            size_t off = 0;
            for (size_t k = 0; k < s; ++k) {
                off += idxs[k].size();
            }
            return off;
        }

        size_t size_max() const {
            size_t res = ragged ? 0 : size();
            for (size_t s = 0; ragged && s < idxs.size(); ++s) {
                res = std::max(res, idxs[s].size());
            }
            return res;
        }

        size_t n_tokens() const {
            return ragged ? off_s(idxs.size()) : size()*n_stream();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
                          size_t kv_stream_stage_bytes = 0,
                          void * kv_stream_phase_arena = nullptr,
                          size_t kv_stream_maximum_pool_bytes = 0,
           llama_sj_kvarn_config   sj_kvarn = llama_sj_kvarn_config(),
        // fork: keep the K rows in device-mapped pinned host memory (QSA raw indexer history)
                            bool   k_host_mapped = false,
        // lightning indexer keys are rotated with the indexer RoPE parameters
        // (fork: last, after the fork's tail - upstream passes it right after name_tag)
                            bool   is_indexer = false,
              ggml_backend_dev_t   dev_override = nullptr,
                        uint32_t   idx_ring_rows = 0);

    ~llama_kv_cache() {
        if (other && shared_mirror_slot >= 0 && other->shared_mirror_refs > 0) {
            auto & sub = other->shared_mirror_subs[(size_t) shared_mirror_slot];
            sub.active = false;
            sub.rows.clear();
            other->shared_mirror_refs--;
        }
        scratch_cancel();
        lsa_idx_forget();
    }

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

    bool has_kv_stream_targets() const override;
    std::vector<llama_kv_stream_target> get_kv_stream_targets() const override;

    bool sj_kvarn_swa_can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    bool sync_shared_mirrors(llama_context * ctx_other) override;
    size_t shared_mirror_bytes() const override { return shared_kv_mirror_bytes; }
    bool shared_meta_all_mirrored() const override { return !shared_meta_unmirrored; }
    // target side: every mirroring drafter re-copies its whole mirror at its next sync
    void shared_mirror_mark_all();

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;

    // --slot-ctx: init_full() sizes the worst-case graph over at most this many cells (0 = the whole cache)
    // (padded up to the decode n_kv step, see LLAMA_NK_KV_PAD)
    void     set_reserve_cap(uint32_t cells);
    uint32_t get_reserve_cap() const         { return reserve_cap; }
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;
    std::vector<uint32_t> get_layer_ids() const;

    // INKKV shared SWA staging: search free cells from cell 0 on every ubatch (first fit), so the used cells of a
    // pool sized for n_seq_max windows stay packed at the front and n_kv follows the cells in use, not the pool
    void set_first_fit(bool on) { first_fit = on; }

    // fork (Q4ARCH-G4): save/restore extra SWA-purged cells during prepare() dry-run (set only on
    // windowed qwen4exp MTP hybrid-idx rings mirrored by an indexer cache)
    void set_swa_dryrun_keep(bool on) { swa_dryrun_keep = on; }

    // --swa-full: the cache keeps the positions behind the window, so no placement by the window (llama_kv_swa_low_margin)
    void set_swa_full(bool on) { swa_full = on; }

    // SJ-KVaRN on both iSWA halves: restoring an empty sequence clears it here as well (llama_kv_cache_iswa)
    void set_sj_kvarn_empty_restore_clear(bool on) { sj_kvarn_empty_restore_clear = on; }
    void set_elastic_fit_keep_mib(uint32_t mib)    { elastic_fit_keep_mib = mib; }
    uint32_t get_idx_ring_rows() const { return idx_ring_rows; }
    bool     has_idx_ring_cell(uint32_t strm, uint32_t cell) const {
        return idx_ring_rows > 0 && strm < idx_ring_cell.size() && idx_ring_cell[strm][cell % idx_ring_rows] == cell;
    }
    // [GH171] the cell whose raw row ring slot `cell % rows` holds now (UINT32_MAX: none)
    uint32_t idx_ring_slot_cell(uint32_t strm, uint32_t cell) const {
        return idx_ring_rows > 0 && strm < idx_ring_cell.size() ? idx_ring_cell[strm][cell % idx_ring_rows] : UINT32_MAX;
    }
    void     mark_idx_ring_cell(uint32_t strm, uint32_t cell) {
        if (idx_ring_rows > 0 && strm < idx_ring_cell.size()) {
            idx_ring_cell[strm][cell % idx_ring_rows] = cell;
        }
    }
    void     invalidate_idx_ring_cell(uint32_t strm, uint32_t cell) {
        if (idx_ring_rows > 0 && strm < idx_ring_cell.size() && idx_ring_cell[strm][cell % idx_ring_rows] == cell) {
            idx_ring_cell[strm][cell % idx_ring_rows] = UINT32_MAX;
        }
    }
    // [ERPROB] LLAMA_CKPT_KEEP_LAYOUT=1: partial saves of an SWA ring keep the cell layout
    llama_state_seq_flags ckpt_keep_layout(llama_state_seq_flags flags, llama_seq_id seq_id) const;
    void     state_write_idx_ring_meta(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags,
                    std::vector<std::vector<uint32_t>> & saved_cells_out) const;
    ggml_tensor * get_k_storage(int32_t il) const;
    ggml_tensor * get_v_storage(int32_t il) const;
    bool get_v_transposed() const;
    // Caller synchronizes and releases these views before the next layer or any cache mutation.
    std::vector<ggml_backend_buffer_ptr> b1_scratch_views(ggml_backend_buffer_type_t buft, int32_t first_unused_layer, uint32_t prompt_cells) const;


    // Borrow unused cache bytes until the consumer is synchronized and releases them.
    std::vector<ggml_backend_buffer_ptr> scratch_borrow(ggml_backend_buffer_type_t buft, size_t chunk_bytes, size_t max_chunks, size_t min_free_bytes, uint32_t guard_tokens, void (*cancel)(void *), void * user);
    bool scratch_safe(uint32_t n_tokens) const;
    // fork (UBSTEP, LLAMA_UB_STEP_FINE): usable bytes of each region scratch_borrow would lend from (same regions,
    // same guard, same alignment; read only). Empty with *why set when scratch_borrow would refuse outright.
    std::vector<size_t> scratch_tails(ggml_backend_buffer_type_t buft, uint32_t guard_tokens, const char ** why) const;

    // fork UBDEFAULT: cells a graph can address after n_new more tokens (padded like get_n_kv); the size for SWA
    // caches (ring placement) and when the cache is full.
    uint32_t reserve_cells(uint32_t n_new) const;
    const void * get_reserve_bound_alias() const { return pad_peer; }
    void scratch_release();
    void scratch_cancel();
    void lsa_idx_invalidate(const char * why, int32_t strm = -1) const; // LSA index/mean caches of this cache's layers only
                                                                        // (strm >= 0: that LLAMA_LSA_MULTI stream only)
    struct lsa_carry { // cells [blk, n) of the block that a checkpoint cuts, for the LSA block means
        struct part { uint32_t il; std::vector<uint8_t> rows[2]; };
        uint32_t blk = 0, n = 0;
        std::vector<part> parts;
    };
    bool lsa_idx_restored(llama_seq_id seq_id, uint32_t strm, uint32_t n, bool same, const lsa_carry & carry) const; // false: invalidate it
    bool lsa_carry_write(llama_io_write_i & io, llama_seq_id seq_id, uint32_t n) const; // false: nothing written
    void lsa_carry_read(llama_io_read_i & io, uint32_t n_parts, lsa_carry & carry) const; // behind its magic and n_parts
    void lsa_ckpt_drop(uint32_t strm, uint32_t c0) const; // the cells from c0 on are gone: no index for checkpoints above it
    void lsa_idx_forget() const; // destructor: free the LSA index/mean caches of the layers this cache owns
    std::vector<const ggml_tensor *> lsa_k_tensors() const;
    void lsa_seal_removed(uint32_t s, const std::vector<uint32_t> & cells, bool keep = false) const; // page-summary seal state of KV stream s
    void lsa_seal_reset(int32_t s) const;                                         // s < 0: every stream
    void lsa_seal_restored(uint32_t s) const;                                     // after a state load into KV stream s

    bool kv_stream_adapt(uint32_t active_tokens, uint32_t query_tokens);
    bool kv_stream_resize_pool(
        size_t pool_bytes, uint32_t active_tokens, uint32_t ring_slots);

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in.
    // a cache that mirrors another one cell for cell (the qwen4exp indexer) cannot search for
    // its own cells here: a second independent search only happens to agree with the first.
    //   sinfos_out: if set, resized to n_stream and filled with the layout used; a stream that
    //               carried no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching for one. it must have one
    //               entry per stream and the entry must match the cell count in the blob,
    //               otherwise the read fails as it would on any other corrupt input
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
          slot_info_vec_t *   sinfos_out,
     const slot_info_vec_t *   sinfos_in);

    // Restore metadata omitted by a raw-key mirror from its owning attention cache.
    void state_mirror_cell_ext(const llama_kv_cache & source, const slot_info_vec_t & slots);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;
    // fork PPLAN: the largest n_kv (padded as get_n_kv) the slot infos sinfos[i0..] reach once applied, plus `extra`
    // cells for later calls of the same prompt; capped at the cache size
    uint32_t get_n_kv_bound(const slot_info_vec_t & sinfos, size_t i0, uint32_t extra) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;
    // fork: false on SJ-KVaRN, block KV streaming and TurboQuant/TQ K/V (get_n_kv_rows() then returns 0)
    bool kv_rows_supported() const;

    // get views of the current state of the cache
    // first: the cell the views start at (window_view)
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t first = 0) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, uint32_t first = 0) const;
    // [SWA_VIEW] the first cell of the part of a window's ring that a small ubatch of one user can see; n_kv becomes its length. 0: all n_kv cells
    uint32_t window_view(const llama_ubatch & ubatch, const slot_info & sinfo, uint32_t & n_kv) const;
    void allow_window_view() { window_view_ok = true; }

    // TurboQuant: get rotation matrices (stored as row-major C arrays)
    // turbo_rotation = R (forward rotation, for Q pre-rotate-queries)
    // turbo_rotation_inv = R^T = R^{-1} (inverse rotation, for V output un-rotation)
    ggml_tensor * get_turbo_rotation() const { return turbo_rotation; }
    ggml_tensor * get_turbo_rotation_inv() const { return turbo_rotation_inv; }

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization
    ggml_tensor * get_turbo_innerq_scale_inv() const { return turbo_innerq_scale_inv; }

    //
    // SJ-KVaRN region-aware cache (sink + ring rows exact fp16, body sealed into low-bit records)
    //
    bool is_sj_kvarn() const { return sj_kvarn.enabled(); }
    uint32_t sj_kvarn_heads_local() const { return sj_kvarn_hkv_local; } // LLAMA_TSPLIT_SJKV_HEADS: 0 = not head-split
    const llama_hparams & get_hparams() const { return hparams; } // the cache owner's hparams (drafter cross-checks)
    ggml_backend_dev_t layer_k_dev(int32_t il) const; // device of layer il's K (its buffer's once allocated, else the layer's)
    // [MU24D-NONSEQ] allow non-contiguous multi-slot batches over SJ-KVaRN per-sequence streams (LLAMA_SJ_NONSEQ=0 disables)
    bool is_sj_kvarn_nonseq_ok() const;
    bool is_hydra_active() const;
    // SJMTP: a shared-cell cache (Gemma 4 assistant drafter) over an SJ-KVaRN cache: the source cache, else null
    const llama_kv_cache * get_sj_src() const { return other && other->is_sj_kvarn() ? other : nullptr; }
    // [SLOT_GAP] can a ubatch hold streams of this cache that are not neighbours (one half of a window cache, one card)
    bool slot_gap_half_ok() const;
    const llama_sj_kvarn_config & get_sj_kvarn() const { return sj_kvarn; }
    void set_pad_peer(const llama_kv_cache * peer) { pad_peer = peer; }
    // SJSWAPLAIN: the bounded SJ-KVaRN sliding-window cache (identity slots, plain rotated rows, no sealed body)
    bool is_sj_kvarn_swa() const { return sj_kvarn.enabled() && sj_kvarn_swa; }
    // SJSWAPLAIN: true on the first call per cache (the per-context "engaged" log line, printed after --fit)
    // (which: 0 = this model's own graph, 1 = an SJMTP drafter graph reading these rows)
    bool sj_swa_plain_first_use(int which) const {
        const bool f = !sj_swa_plain_logged[which]; sj_swa_plain_logged[which] = true; return f;
    }
    // SJ-KVaRN fused write rotation (#139): cpy_k/cpy_v rotate K/V inside the TQ6_0 cache write
    bool sj_kvarn_fused_rot() const { return sj_kvarn_fused_rot_on; }
    // SJKV128: 128-wide K/V heads stored as 256-wide head pairs (the graph pads Q to the pair; see llama_kv_cache)
    bool sj_kvarn_pair128() const { return hparams_pair128 != nullptr; }
    // INKKV candidate A (LLAMA_INKKV_KUNROT): K stored un-rotated, V rotated; the FA node keeps Q un-rotated
    bool sj_kvarn_kunrot() const { return sj_kvarn_kunrot_on; }
    // EXPERIMENTAL WUSH-KV (arXiv 2609.38121): per-layer transforms replacing the Hadamard; nullptr = Hadamard layer
    struct sj_wush_layer {
        ggml_tensor * aq = nullptr; // F32 [D, D, n_head_kv]: q' = AQ q   (row-major per head, ggml_mul_mat(A, x) = A x)
        ggml_tensor * ak = nullptr; // k' = AK k
        ggml_tensor * av = nullptr; // v' = AV v
        ggml_tensor * ao = nullptr; // o  = AO o'
    };
    const sj_wush_layer * get_sj_wush(int32_t il) const {
        auto it = sj_wush.find(il);
        return it == sj_wush.end() ? nullptr : &it->second;
    }
    bool has_sj_wush() const { return !sj_wush.empty(); }
    // SJKV128 head pairs: 128-point block rotation (each 128-wide head on its own, see build_attn)
    int  sj_kvarn_rot_group() const { return hparams_pair128 || sj_kvarn.body_type == GGML_TYPE_TURBO4_0 ? 128 : 256; }
    ggml_tensor * get_sj_kvarn_body(int32_t il) const;
    bool maintain_sj_kvarn(llama_context * lctx);
    // [B1] layer-major prefill: every ubatch of the call is applied up front, so the seal bookkeeping of each one is
    // saved after its apply (b1_sj_save, which also advances B and takes the paged records the way maintenance
    // would), restored before each of its layer slices (b1_sj_seek), and each slice seals its own layers only
    // (b1_sj_seal). One sequence per call.
    void b1_sj_begin(llama_seq_id seq_id); // before the call's first apply: snapshot the bookkeeping for b1_sj_rewind
    void b1_sj_save(size_t i);
    bool b1_sj_seek(size_t i);
    bool b1_sj_seal(llama_context * lctx, int32_t il0, int32_t il1);
    void b1_sj_rewind(); // undo the bookkeeping of a call whose ubatches were applied but never computed
    // [INKB1] layer-major prompt on an iSWA memory: the SWA half reuses its cells within a call, so the cell metadata of
    // every ubatch is kept (llama_kv_cache_context::b1_save_cells) and swapped in before its graphs. All streams.
    bool b1_cells_supported() const { return other == nullptr && v_cells_impl.use_count() == 1; } // no cell sharing
    llama_kv_cells_vec b1_cells_copy() const { return v_cells; }
    void b1_cells_swap(llama_kv_cells_vec & cells) { std::swap(v_cells, cells); }
    // [INKB1] undo of a call's applies while none of its graphs has started: the heads, and either all the cell
    // metadata (whole: a cache that reuses cells within the call) or the cells the call fills, which must all be empty
    // and distinct before it (then apply_ubatch touches no other cell). false: no exact undo, nothing kept.
    bool b1_undo_mark(const slot_info_vec_t & sinfos, bool whole);
    void b1_undo();
    int32_t compress_sj_kvarn_idle(llama_context * lctx, llama_seq_id seq_id, llama_pos accepted_end, llama_pos keep_from = -1);
    // sealed end: of the sequence's stream (seq_id >= 0), or the largest over all streams (seq_id < 0)
    uint32_t get_sj_kvarn_sealed_end(llama_seq_id seq_id = -1) const;
    // largest position <= pos that seq_rm(pos, -1) can truncate to: pos itself unless pos lies inside the sealed body
    // below the intact ring rows, then the group boundary below it
    llama_pos sj_kvarn_rm_floor(llama_seq_id seq_id, llama_pos pos) const;
    // INKKV v2: [n_kv, T] F16 mask of the cells at distance >= extent from each row (0), -inf elsewhere (one sequence)
    // returns the far visible end: 1 + the last far-visible mask column over all rows (0: none)
    int64_t   set_input_sj_far_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    bool      has_layer(int32_t il) const { return map_layer_ids.count(il) != 0; }
    // [INKB1] the layer whose K or V cache (or one of its stream views) is t, -1 for none (in-call checkpoint rows)
    int32_t   layer_of_tensor(const ggml_tensor * t) const {
        for (const auto & layer : layers) {
            if (t == layer.k || t == layer.v || std::find(layer.k_stream.begin(), layer.k_stream.end(), t) != layer.k_stream.end() ||
                    std::find(layer.v_stream.begin(), layer.v_stream.end(), t) != layer.v_stream.end()) {
                return (int32_t) layer.il;
            }
        }
        return -1;
    }
    // INKKV: would seq_rm(seq_id, p0, p1) succeed? (no change; hybrid memories ask before touching the recurrent state)
    bool      sj_kvarn_can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    uint32_t get_sj_kvarn_visible_end() const { return sj_kvarn_st[0].N; }
    uint32_t get_sj_kvarn_capacity() const { return sj_kvarn_cap; }
    // bytes of open rows in an exact checkpoint of this sequence that is taken when an ubatch of n_new more cells has run
    size_t get_sj_kvarn_open_bytes(llama_seq_id seq_id, uint32_t n_new) const;

    // [SJLAZY] exact checkpoints whose open rows stay in the ring (LLAMA_STATE_SEQ_FLAGS_SJ_LAZY); see llama-ext.h
    bool    sj_rows_open(llama_seq_id seq_id, uint64_t & life, int32_t & lo, int32_t & hi) const;
    int32_t sj_rows_left(llama_seq_id seq_id, uint64_t life, int32_t lo) const;
    size_t  sj_rows_get (llama_seq_id seq_id, uint64_t life, int32_t from, int32_t to, uint8_t * dst, size_t size) const;
    bool    sj_rows_put (llama_seq_id seq_id, uint64_t life, int32_t lo, int32_t hi, int32_t next, const llama_sj_kvarn_rows * rows, size_t n_rows);
    // [#197] position grid of the seal schedule (0 = off): the splitter must not let a ubatch cross a grid line
    uint32_t get_sj_kvarn_pos_grid() const { return sj_kvarn_grid; }
    // [#197] ubatch split grid (full grid mode only, 0 otherwise)
    uint32_t get_sj_kvarn_split_grid() const { return sj_kvarn_split_grid; }
    // [PCR1] before a re-prefill of seq_id from the grid point p0: reopen to the cold sealed end at p0 (see .cpp)
    bool sj_kvarn_prefill_cut(llama_seq_id seq_id, llama_pos p0);
    // [PCR1] the ring still holds every staging row a cold prefill of [0, p0) keeps exact (the cut can be bit-identical)
    bool sj_kvarn_cut_in_reach(llama_seq_id seq_id, llama_pos p0) const;
    uint32_t get_sj_kvarn_sink() const { return sj_kvarn.sink; }
    uint64_t get_sj_kvarn_maintenance_count() const { return sj_kvarn_maintenance_count; }
    uint64_t get_sj_kvarn_maintenance_groups() const { return sj_kvarn_maintenance_groups; }
    bool has_sj_kvarn_maintenance() const {
        for (const auto & st : sj_kvarn_st) { if (st.B_pending > st.B) { return true; } }
        return false;
    }
    // multi-stream: the record pool is paged (per-stream group tables, see sj_kvarn_stream)
    bool sj_kvarn_is_paged() const { return sj_kvarn_paged; }
    // records free in the paged pool (0 when not paged)
    uint32_t get_sj_kvarn_free_records() const { return (uint32_t) sj_kvarn_free.size(); }
    // padded attended position count of one stream (the per-stream FA n_kv of a multi-stream ubatch)
    uint32_t get_sj_kvarn_n_kv_stream(uint32_t strm, uint32_t n_tps = 0) const;

    // I32[GGML_SJKVARN_DESC_N_ENTRIES] graph input consumed by the seal op and the attention op
    // multi-stream (paged) caches: I32[GGML_SJKVARN_DESC_N_ENTRIES + n_groups_seq, n_stream of the ubatch], one row per stream
    ggml_tensor * build_input_sj_kvarn_desc(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void set_input_sj_kvarn_desc(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo, int tier = 0, bool force_full_hkv = false) const;
    uint32_t sj_kvarn_window_arc(uint32_t strm, llama_pos q_min) const;
    // tier (0 interior, 1 edge) and body bits of a model layer
    int get_sj_kvarn_layer_tier(int32_t il, uint32_t & bits_k, uint32_t & bits_v) const;
    bool has_sj_kvarn_edge_tier() const { return sj_kvarn_n_layers_edge > 0; }
    bool has_sj_kvarn_mixed_split() const { return sj_kvarn_mixed_split; }
    bool is_sj_kvarn_layer_split(int32_t il) const;
    bool has_lsa_resident() const { return lsa_has_resident; }
    bool kv_tier_enabled() const { return kv_tier.active() || !kv_tier_pending.empty(); }
    bool kv_tier_stage3_hybrid() const { return kv_tier.any_stage3_hybrid(); }
    int64_t kv_tier_resident_cells() const;
    llama_kv_tier_runtime & get_kv_tier() { return kv_tier; }
    bool kv_tier_evaluate_live(uint32_t min_groups_needed = 0, bool exact_demand = false, uint32_t extra_alloc_count = 0);

    // seal the groups that this ubatch pushed out of the tail: k_store/v_store are the set_rows outputs of cpy_k/cpy_v
    ggml_tensor * build_sj_kvarn_seal(ggml_context * ctx, ggml_tensor * k_store, ggml_tensor * v_store, ggml_tensor * desc, int32_t il) const;
    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    // drafts: the window of a sequence counts from its last certain token, not from its drafts (swa_certain). In a pool that is full this needs more
    // cells than there are: hold gives up then (drafts_no_room), hold_if_room falls back to ignore = the drafts count, too
    enum class drafts { hold, hold_if_room, ignore };
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches, drafts mode = drafts::hold_if_room);
    uint32_t drafts_no_room() const { return swa_no_room; } // that many rows of the last batch may be drafts, and it did not fit for them. 0: it did
    llama_seq_id prepare_cow_writes(const slot_info_vec_t & slots);
    bool has_cow_pages() const { return cow_alias != nullptr; }

    // update the KV cache (stream copies and K-shift). Returns true if a compute graph ran;
    // when ok_out is non-null, sets *ok_out = false if VMM mapping failed (remaining copies stay queued).
    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info, bool * ok_out = nullptr);

    void restore_sc_info(const stream_copy_info & pending);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // the position that the window of a sequence counts from when its cells are given away
    llama_pos swa_pos_last(const llama_kv_cells & cells, llama_seq_id seq_id) const {
        const llama_pos last = cells.seq_pos_max(seq_id);
        return (size_t) seq_id < swa_certain.size() && swa_certain[seq_id] >= 0 ? std::min(last, swa_certain[seq_id]) : last;
    }

    // find_slot() may reuse this occupied cell: every sequence holding it masks it
    bool cell_swa_reusable(const llama_kv_cells & cells, uint32_t idx) const;

    // the lowest cells of a window cache that are empty or masked for at least llama_kv_swa_low_margin() positions; false: not enough of them
    bool find_slot_swa_low(const llama_kv_cells & cells, uint32_t head, uint32_t n_tokens, std::vector<uint32_t> & idxs) const;

    // TREE1SEQ (llama_tree1seq_set / llama_tree1seq_commit): tree verify in one sequence on a plain KV cache.
    // arm: the next ubatch that holds `seq` carries the tree as its last n_cols rows of that seq (parent[c] < c, depth-
    // first pre-order, positions = column 0's + depth); record (after the real apply_ubatch) maps the columns to their
    // cells; patch clears, in every tree row of the KQ mask, the tree cells that are not that node's ancestors; commit
    // moves the accepted path's K/V rows to the cells of depths 1..k and frees every other tree cell.
    // Decline (never an assert): check_batch drops an arm whose batch breaks the layout (llama_decode then refuses
    // the batch only if its positions fall); plan (init_batch, all ubatches placed) declines a tree split across
    // ubatches or on non-consecutive cells: the mask still hides the non-ancestors (the chain columns are exact) and
    // commit keeps a chain prefix only (llama_tree1seq_declined tells the caller to walk the chain).
    struct tree1seq_view {
        llama_seq_id     seq      = -1;
        llama_pos        pos0     = -1;
        const int32_t  * parent   = nullptr;
        const int32_t  * depth    = nullptr;
        const int32_t  * col_ub   = nullptr;
        const uint32_t * col_cell = nullptr;
        int32_t          n_cols   = 0;
    };

    const char * tree1seq_unsupported() const; // nullptr = supported
    bool tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols);
    void tree1seq_disarm(llama_seq_id seq) { tree1.erase(seq); }
    bool tree1seq_armed(llama_seq_id seq) const { auto it = tree1.find(seq); return it != tree1.end() && it->second.armed; }
    const char * tree1seq_declined(llama_seq_id seq) const { auto it = tree1.find(seq); return it == tree1.end() ? nullptr : it->second.declined; }
    void tree1seq_set_declined(llama_seq_id seq, const char * why);
    llama_pos tree1seq_pos0(llama_seq_id seq) const;
    void tree1seq_check_batch(const llama_batch & batch);
    void tree1seq_plan(const std::vector<llama_ubatch> & ubatches, const slot_info_vec_t & sinfos);
    void tree1seq_sj_capture_pre(const slot_info & sinfo, const llama_ubatch & ubatch);
    bool tree1seq_has_any() const { return !tree1.empty(); }
    uint32_t tree1seq_armed_cols() const;
    llama_batch_allocr::seq_compat_fn tree1seq_mix_compat(
            const llama_batch_allocr & balloc, uint32_t n_ubatch, std::vector<uint32_t> & seq_n,
            const llama_batch_allocr::seq_compat_fn & prev = nullptr) const;
    void tree1seq_record(const slot_info & sinfo, const llama_ubatch & ubatch);
    void tree1seq_end(const std::vector<llama_ubatch> & ubatches); // the decode context of these ubatches is gone
    void tree1seq_b1_decline(); // INKB1 replay applies every ubatch up front: chain fallback
    bool tree1seq_live(const llama_ubatch * ubatch) const;
    bool tree1seq_get_live(const llama_ubatch * ubatch, tree1seq_view & out) const;
    void tree1seq_patch_mask(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    bool tree1seq_pos_mask_keep(const llama_ubatch * ubatch, int64_t n_kv, ggml_pos_mask_params & p, std::vector<int32_t> & desc) const;
    bool tree1seq_commit(llama_seq_id seq, const int32_t * path_cols, int32_t n, llama_context * lctx = nullptr);

    // GPU Tail Speculative Draft-Ahead (LLAMA_MTP_DRAFT_AHEAD=1):
    // O(1) check that cells [0..base_pos-1] hold contiguous seq_id with empty staging cells [base_pos..base_pos+n_extra-1]
    // and that SJ-KVaRN (if active) will not seal or wrap during staging; commit accepted rows without re-evaluation.
    bool ahead_can_stage(llama_seq_id seq_id, llama_pos base_pos, int32_t n_extra) const;
    bool ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t n_keep_catchup,
            int32_t scratch_cell, bool keep_draft_row, llama_context * lctx);

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    // fork: exact per-row causal cell range [lo, hi) (I32 [2, n_tok_s, 1, n_stream]) when KV cells form a contiguous monotonic prefix
    bool can_use_causal_mrange(const llama_ubatch * ubatch, uint32_t n_kv, bool causal_attn, bool is_reserve, const slot_info * sinfo = nullptr) const;
    bool set_input_causal_mrange(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t n_kv, bool causal_attn, const slot_info * sinfo = nullptr) const;
    // fork: the dense KQ mask fill behind set_input_attn_mask (rows: upstream kv_rows, nullptr = all n_kv cells)
    void set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn,
            const int32_t * rows = nullptr, bool block_uniform = false, bool allow_defer = true) const;
    // self-draft: causal verify rows + bidirectional draft rows (llama-selfdraft.h)
    void set_input_kq_mask_solo(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    // LLAMA_KQ_POSMASK: defer dst as a position-compare descriptor (false: the caller fills it on the host);
    // tree: also fold the TREE1SEQ ancestor drops (tree1seq_patch_mask) into the per-row keep window
    bool set_input_kq_mask_pos(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool tree = false) const;
    // LLAMA_KQ_MASKFREE: write the position descriptor input (ggml-fa-kqpos.h) of a ubatch into dst
    void set_input_kq_pos(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, bool block_uniform) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_lsa_pos   (ggml_tensor * cell_pos, ggml_tensor * q_pos, const llama_ubatch * ubatch) const; // LSA probe
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    // strictly-past mask for read-only LoopCD coda pass (masks out current ubatch cells: pos >= seq_pos_min)
    void set_input_past_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_inklsa(const struct llama_inklsa_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const;
    int64_t set_input_inklsa_sj(const struct llama_inklsa_inputs & in, const llama_kv_cache * kv_swa, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_inkrel(const struct llama_inkrel_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // attention sinks for a sliding-window cache: positions [0, n) are never SWA-masked or evicted
    void set_swa_sink(uint32_t n) { n_swa_sink = n; }
    // INKKV debug (LLAMA_INKKV_SWA_CHECK=1): verify a sliding-window mask against the cell positions (llama-kv-cache-swacheck.cpp)
    void check_swa_mask(const ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // fork (SURGE-cache, elastic KV; LLAMA_ELASTIC_KV=1, or auto-ON on Linux for kv_size > 65536):
    // keeps SJ-KVaRN sealed-record pools (across N >= 1 GPUs under -sm layer) in per-device CUDA VMM buffers
    // with compact boot backing and on-demand 16K-token growth / shrink. Implemented in llama-kv-elastic.cpp.
    bool   elastic_on() const { return !elastic_bufs.empty(); }
    // record groups that hold physical cells [0, n_cells), rounded up to the mapping step
    uint32_t elastic_groups_for(uint32_t n_cells) const;
    uint32_t elastic_groups() const { return elastic_n_groups; }
    // physical KV cell count in use on a stream / sequence (including SJ-KVaRN live frontier and pending seals)
    uint32_t elastic_stream_used_cells(uint32_t strm) const;
    uint32_t elastic_seq_used_cells(llama_seq_id seq_id) const;
    uint32_t elastic_used_cells_max() const;
    // bytes the record pools take with g groups mapped (before page rounding)
    size_t elastic_bytes(uint32_t g) const;
    size_t elastic_mapped() const;
    // fork (ELASTICMEM): elastic buffer device(s), virtual reservation size, live-position record bytes, and per-device growth need
    struct elastic_dev_need { ggml_backend_dev_t dev = nullptr; size_t bytes = 0; };
    ggml_backend_dev_t elastic_device() const;
    std::vector<ggml_backend_dev_t> elastic_devices() const;
    size_t elastic_mapped_dev(ggml_backend_dev_t dev) const;
    size_t elastic_reserved() const;
    size_t elastic_reserved_dev(ggml_backend_dev_t dev) const;
    size_t elastic_live_bytes() const;
    size_t elastic_live_bytes_dev(ggml_backend_dev_t dev) const;
    void   elastic_bind_backend(ggml_backend_t be);
    std::vector<elastic_dev_need> elastic_need_per_device(uint32_t target_groups) const;
    // map exactly the groups for physical cells [0, n_cells) (shrink only if `shrink`); false: no VRAM for it, nothing changed
    bool   elastic_fit(uint32_t n_cells, bool shrink);
    // set by the context: make `bytes` of VRAM free on `dev`; called when a fit inside the cache
    // (a ubatch past the mapping, a state read) is short of VRAM
    std::function<bool(ggml_backend_dev_t, size_t)> elastic_make_room;
    // fork (ELASTICMEM): prepare()-safe make_room (capped below PRIO_COMPUTE_ROWS so compute rows never shrink
    // after turn_ubatch is split) and remaining TRANSIENT growth query (max(0, peak - cur)) for the keep line.
    std::function<bool(ggml_backend_dev_t, size_t)> elastic_make_room_prepare;
    std::function<size_t(ggml_backend_dev_t)>       elastic_transient_growth;
    ggml_backend_t                                  elastic_be = nullptr; // fork (ELASTICMEM): owning CUDA backend for stream-scoped map/unmap
    bool               kv_tier_on() const     { return kv_tier.active(); }
    bool               kv_tier_late() const   { return kv_tier.late_cutover_any(); }
    ggml_backend_dev_t kv_tier_device() const { return kv_tier.active() ? kv_tier.get_entries()[0].dev : nullptr; }
    void               kv_tier_bind_backend(ggml_backend_dev_t dev, ggml_backend_t be) { kv_tier.bind_backend(dev, be); }
    // a compute buffer cannot grow: move Stage 1 to host memory now; true if a cache left Stage 1
    bool               kv_tier_emergency_move();
    void               kv_tier_set_draft_room(std::function<int64_t(ggml_backend_dev_t, bool)> fn) { kv_tier.set_draft_room(std::move(fn)); }
    double             kv_tier_moe_reserve_mib(ggml_backend_dev_t dev, double moe_margin_mib = 0.0, double * keep_part_mib = nullptr) const;
    size_t             kv_tier_planned_host_bytes() const { return kv_tier.planned_deferred_host_bytes(); }
    int32_t            kv_tier_last_reject_code() const { return int32_t(kv_tier.last_reject_code()); }
    const char *       kv_tier_last_reject_message() const { return kv_tier.last_reject_message(); }
    ggml_backend_t     kv_tier_be = nullptr;  // fallback owning CUDA backend for stream-scoped KV-tier VMM sync/unmap
    // fork (WIN0LOAN, LLAMA_ELASTIC_KV_MU=1): the shared record pool of several slots in the VMM buffer. Records go out
    // lowest id first, so the ones in use sit below elastic_records_hw(); the context keeps the pages of the records
    // below the high-water mark plus one call's worth mapped, never fewer than LLAMA_ELASTIC_KV_MU_PCT % (default 80)
    // of the pool, and lends the rest (the draft window loan, the prompt compute rows)
    bool     elastic_paged() const { return elastic_buf != nullptr && sj_kvarn_paged; }
    uint32_t elastic_records_hw() const;                  // highest record in use (or lent as scratch) + 1
    uint32_t elastic_paged_min_groups(uint32_t n_tokens) const; // lowest mapped bound covering n_tokens from sj_kvarn_free
    uint32_t elastic_paged_want(uint32_t n_tokens) const; // groups to have mapped before a call of n_tokens tokens
    uint32_t elastic_step_groups() const { return elastic_step; }
    uint32_t elastic_boot_groups_count() const { return elastic_boot_groups > 0 ? elastic_boot_groups : elastic_step; }
    bool     elastic_kv_lend_on() const { return elastic_kv_lend_active; }
    size_t   elastic_keep_line(ggml_backend_dev_t dev) const; // fit free target + max(0, transient_peak - cur) + 64 MiB
    bool     elastic_can_map_groups(uint32_t g) const;        // single keep-line cap check used by every MU map site
    bool     elastic_fit_groups(uint32_t g, bool shrink); // map exactly g groups/head (shrink only if `shrink`)
    bool     elastic_try_map_groups(uint32_t g, size_t need_total = 0); // map at least g groups (make_room + recompute + retry, no throw)
    void     elastic_require_groups(uint32_t g);          // at least g groups mapped (asks elastic_make_room); throws
    // fork (ELASTICMEM): paged elastic KV per-call cap/OOM state (set in elastic_kv_prepare / prepare(), read by decode)
    bool         elastic_is_map_capped() const { return elastic_map_capped; }
    void         elastic_reset_call_failed()   { elastic_failed_g_call = UINT32_MAX; }
    void         elastic_set_map_failed(uint32_t g) { elastic_map_capped = true; elastic_failed_g_call = std::min(elastic_failed_g_call, g); }
    llama_seq_id elastic_oom_seq() const { return elastic_oom_seq_id; }
    int32_t      elastic_oom_seq_delta(llama_seq_id seq_id) const;
    uint32_t     elastic_mapped_pos() const;
    uint32_t     elastic_capacity_pos() const;
    uint32_t     elastic_seq_owned_pos(llama_seq_id seq_id) const;
    uint32_t     elastic_unowned_pos(uint32_t capacity_pos, const llama_seq_id * active_seqs, int32_t n_active,
                                     uint32_t * active_shared_pos = nullptr, uint32_t * fixed_slot_pos = nullptr) const;
    void         elastic_clear_oom()     { elastic_oom_seq_id = -1; elastic_oom_seq_deltas.clear(); }

    // Opt-in single-range interleaved VMM KV pool (LLAMA_KV_VMM_POOL=1) and
    // lazy per-slot SJ-KVaRN staging VMM (LLAMA_SLOT_STATE_LAZY=1).
    bool   vmm_pool_on()             const { return !vmm_slabs.empty(); }
    size_t vmm_pool_mapped_bytes()   const;
    size_t vmm_pool_reserved_bytes() const;
    size_t vmm_pool_n_slabs()        const { return vmm_slabs.size(); }
    size_t vmm_pool_cell_stride(size_t slab_idx) const {
        return slab_idx < vmm_slabs.size() ? vmm_slabs[slab_idx].cell_stride : 0;
    }
    bool   sj_lazy_on()             const { return !sj_lazy_bufs.empty(); }
    size_t sj_lazy_mapped_bytes()   const;
    size_t sj_lazy_reserved_bytes() const;
    void   vmm_pool_bind_backend(ggml_backend_t be);

    // On-demand VMM backing for contiguous plain KV (q8_0/f16/etc. long-ctx) and 8-bit indexer KV across N >= 1 GPUs:
    // keeps k->nb[1] and v->nb[1] contiguous (zero kernel changes) while mapping only [0, mapped_cells[s]) per stream.
    bool   elastic_idx_on() const { return !elastic_idx_bufs.empty(); }
    bool   elastic_plain_on() const { return !elastic_idx_bufs.empty() && elastic_plain_active; }
    ggml_backend_dev_t elastic_idx_device() const;
    std::vector<ggml_backend_dev_t> elastic_idx_devices() const;
    size_t elastic_idx_mapped() const;
    size_t elastic_idx_mapped_dev(ggml_backend_dev_t dev) const;
    size_t elastic_idx_reserved() const;
    size_t elastic_idx_reserved_dev(ggml_backend_dev_t dev) const;
    size_t elastic_idx_live_bytes() const;
    size_t elastic_idx_live_bytes_dev(ggml_backend_dev_t dev) const;
    size_t elastic_idx_need_bytes(const std::vector<uint32_t> & want_cells) const;
    std::vector<elastic_dev_need> elastic_idx_need_per_device(const std::vector<uint32_t> & want_cells) const;
    uint32_t elastic_idx_used_max_p1(uint32_t strm) const;
    uint32_t elastic_idx_step_cells() const { return elastic_idx_step; }
    uint32_t elastic_idx_boot_cells_count() const { return elastic_idx_boot_cells; }
    const std::vector<uint32_t> & elastic_idx_mapped_vec() const { return elastic_idx_mapped_cells; }
    std::vector<uint32_t> elastic_idx_compute_want(
            const slot_info             * active_sinfo,
            const std::vector<uint32_t> * extra_raw      = nullptr,
            bool                        * full_reset_out = nullptr) const;
    bool   elastic_idx_fit_cells(const std::vector<uint32_t> & want_cells, bool allow_unmap);
    bool   elastic_idx_sync(const slot_info * active_sinfo, bool allow_unmap);
    bool   elastic_idx_ensure_stream_cells(uint32_t strm, uint32_t n_cells);

    // fork (SWA-GROW, LLAMA_INK_SWA_GROW=1, off by default; llama-kv-swa-grow.cpp): a single-stream window cache
    // re-allocates its K/V tensors with n cells and keeps its live cells (indices kept when they fit, else packed in
    // position order; cells no query can attend again go first). The caller has synchronized and dropped every graph
    // that holds the old tensors. The new buffer is allocated beside the old one (device copy); only when that fails
    // the kept rows go to host memory, the old buffer is freed and make_room(bytes) is asked for VRAM before a retry.
    // False (nothing changed) when the cache cannot be resized or no size fits; throws only when even the old size
    // cannot be allocated again after the make_room retry.
    const char * swa_resize_why_not() const; // nullptr: resizable, else the check that failed
    bool   swa_resize_ok() const { return swa_resize_why_not() == nullptr; }
    bool   swa_resize_fits(uint32_t n) const; // the live cells (less the SWA-masked ones) fit in n cells
    bool   swa_resize(uint32_t n, const std::function<bool(size_t)> & make_room = nullptr);
    size_t swa_cell_bytes() const; // K + V bytes of one cell over all layers

    // fork (WIN0LOAN, llama-kv-dwin.cpp): a multi-sequence unified MTP draft window cache whose window moves between
    // a floor (the boot window, which the fit counted) and a ceiling. Before each batch is placed (init_batch) and
    // before a state read, the window becomes the largest one that fits the cache's current cells with every live
    // sequence plus its new tokens; the cells themselves change only through swa_resize (the context's draft loan).
    void     dwin_init(uint32_t floor, uint32_t max, uint32_t slack, uint32_t cap_max);
    bool     dwin_on() const { return dwin_max > dwin_floor; }
    uint32_t dwin_window() const { return n_swa; }
    uint32_t dwin_floor_window() const { return dwin_floor; }
    uint32_t dwin_max_window() const { return dwin_max; }
    uint32_t dwin_cells_floor() const { return dwin_cap_floor; } // boot cells: never shrunk below
    uint32_t dwin_cells_max() const { return dwin_cap_max; }     // cells that hold the ceiling for every sequence
    // cells that window W needs with every live sequence plus n_new[s] new tokens (empty n_new = none), + slack
    uint64_t dwin_need(uint32_t W, const std::vector<uint32_t> & n_new, uint32_t extra_per_seq = 0) const;
    // the largest window in [floor, max] whose need fits `cells` (floor when even that does not fit)
    uint32_t dwin_fit(uint32_t cells, const std::vector<uint32_t> & n_new, uint32_t extra_per_seq = 0) const;
    // longest live sequence (positions), for the loan's grow decision
    uint32_t dwin_longest() const;
    // set the window for `n_cells` (0 = get_size()) and these new tokens; returns the window
    uint32_t dwin_apply(const std::vector<uint32_t> & n_new, const char * why, uint32_t n_cells = 0);
    ggml_backend_dev_t dwin_device() const; // the device of the cache's buffer (nullptr: host / none)
    uint32_t get_swa_sink() const { return n_swa_sink; }
    // fork (Q4ARCH-G4): SWA window accessors for windowed hybrid-idx and in-graph MTP guards
    uint32_t       get_n_swa()    const { return n_swa; }
    llama_swa_type get_swa_type() const { return swa_type; }

    // fork (UBLOAN, LLAMA_UBLOAN=1, off by default; llama-kv-ubloan.cpp): a full-attention SJ-KVaRN cache created
    // with sj_kvarn.ring_ubatch < n_ubatch sizes its ring (tail + group + 2 x rows) for `rows` = ring_ubatch (the
    // decode size, also the restore grid). ubloan_resize(rows) re-points
    // the layers' K/V at a separate buffer sized for more rows (a prompt ubatch up to n_ubatch) or back at the boot
    // tensors, copying the live rows. The caller has synchronized and dropped every graph that holds K/V tensors.
    const char * ubloan_why_not() const; // nullptr: resizable now, else the check that failed
    bool     ubloan_on()       const { return ubloan_dec > 0; }
    uint32_t ubloan_rows()     const { return ubloan_cur; }
    uint32_t ubloan_rows_dec() const { return ubloan_dec; }
    uint32_t ubloan_rows_top() const { return ubloan_top; }
    size_t   ubloan_bytes(uint32_t rows) const; // K + V bytes of all layers at that size
    bool     ubloan_can_resize(uint32_t rows) const; // false when the resize would refuse (no graph reset needed)
    bool     ubloan_resize(uint32_t rows);
    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    // fork (WIN0LOAN): dynamic draft window bounds (dwin_max > dwin_floor = on)
    uint32_t dwin_floor     = 0;
    uint32_t dwin_max       = 0;
    uint32_t dwin_slack     = 0;
    uint32_t dwin_cap_floor = 0;
    uint32_t dwin_cap_max   = 0;
    uint32_t dwin_logged    = 0; // last window logged (log at x2 steps)

    uint32_t ubloan_dec = 0; // rows at boot (0 = off)
    uint32_t ubloan_cur = 0; // rows now
    uint32_t ubloan_top = 0; // n_ubatch
    uint32_t ubloan_extra_rows = 0;    // rows past sink + cap (the appended F16 sink), kept at the end
    uint32_t ubloan_geom_cap(uint32_t rows) const;
    struct ubloan_tensors { std::vector<ggml_tensor *> k, v, ks, vs; };
    ubloan_tensors ubloan_boot;  // the boot K/V (in ctxs_bufs, sized for ubloan_dec rows)
    ggml_context_ptr        ubloan_ctx; // the grown K/V while ubloan_cur > ubloan_dec
    ggml_backend_buffer_ptr ubloan_buf;

    // fork (SWA-GROW): the cells kept at n_new and where they go; false if they do not fit (or a K shift is pending)
    bool swa_plan(uint32_t n_new, std::vector<uint32_t> & keep, std::vector<uint32_t> & dst, bool & same) const;

    void     elastic_init(); // after the buffers are allocated
    void     kv_tier_init(); // Dynamic Tiered KV Cache (LLAMA_KV_TIER=auto, engages when KV exceeds VRAM)
    void     kv_tier_reclaim_if_empty();
    bool     kv_tier_require_groups(uint32_t g);
    bool     kv_tier_prepare_restore(uint32_t n_rec);
    uint32_t kv_tier_boot_groups() const;
    uint32_t kv_tier_boot_groups_for(ggml_backend_buffer_type_t buft) const;
    uint32_t kv_tier_full_groups_for(ggml_backend_buffer_type_t buft) const;
    size_t   kv_tier_mapped_estimate_groups(const ggml_context * ctx, ggml_backend_buffer_type_t buft, uint32_t groups) const;
    size_t   kv_tier_boot_mapped_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const;
    size_t   kv_tier_fit_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const; // what a fit counts for the buffer
    size_t   kv_tier_unmapped_growth_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const;
    llama_kv_tier_runtime kv_tier;
    struct kv_tier_pending_info {
        ggml_backend_dev_t dev = nullptr;
        llama_kv_tier_spec spec{};
        int64_t            hot_ceiling_cells    = 0;
        bool               has_hot_ceiling      = false;
        bool               hot_ceiling_explicit = true;
        int64_t            floor_cells          = 0;
        int64_t            window_cells         = -1;
        bool               lsa_active           = false;
        bool               explicit_full_gpu_kv = false;
    };
    std::map<ggml_backend_buffer_type_t, kv_tier_pending_info> kv_tier_pending;
    // fork (ELASTICMEM): boot-share mapping and no_alloc breakdown estimate for the paged shared record pool
    using elastic_first_fn = void (*)(const size_t *, const size_t *, int);
    uint32_t         elastic_mu_boot_groups() const;
    size_t           elastic_boot_mapped_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const;
    elastic_first_fn elastic_arm_boot_ranges(const ggml_context * ctx, ggml_backend_buffer_type_t buft);
    // the body pages needed for positions up to n_pos are mapped (asks elastic_make_room if short); throws if impossible
    void elastic_require(uint32_t n_cells);
    struct elastic_buf_entry {
        ggml_backend_dev_t    dev = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_backend_t        be  = nullptr;
    };
    bool is_elastic_buf(ggml_backend_buffer_t b) const {
        if (b == nullptr) { return false; }
        for (const auto & e : elastic_bufs) {
            if (e.buf == b) { return true; }
        }
        return false;
    }
    bool is_elastic_idx_buf(ggml_backend_buffer_t b) const {
        if (b == nullptr) { return false; }
        for (const auto & e : elastic_idx_bufs) {
            if (e.buf == b) { return true; }
        }
        return false;
    }
    std::vector<elastic_buf_entry> elastic_bufs;
    ggml_backend_buffer_t elastic_buf = nullptr; // mirrors elastic_bufs[0].buf for compatibility
    uint32_t elastic_n_groups = 0, elastic_step = 0, elastic_boot_groups = 0, elastic_failed_g_call = UINT32_MAX;
    uint32_t elastic_fit_keep_mib = 0;
    uint32_t elastic_boot_partial_cnt = 0;
    bool     elastic_boot_partial = false, elastic_map_capped = false, elastic_kv_lend_active = false;
    std::vector<elastic_buf_entry> elastic_idx_bufs;
    ggml_backend_buffer_t elastic_idx_buf = nullptr; // mirrors elastic_idx_bufs[0].buf for compatibility
    uint32_t elastic_idx_step = 0, elastic_idx_boot_cells = 0, elastic_idx_boot_target = 0;
    uint32_t elastic_idx_boot_partial_cnt = 0;
    size_t   elastic_idx_row_bytes = 0;
    bool     elastic_idx_boot_partial = false;
    bool     elastic_plain_active = false;
    std::unordered_map<const ggml_tensor *, std::pair<size_t, size_t>> elastic_idx_raw_meta;
    std::vector<uint32_t> elastic_idx_mapped_cells;
    llama_seq_id elastic_oom_seq_id = -1; // seq whose growth could not be mapped in prepare()
    std::vector<int32_t> elastic_oom_seq_deltas; // indexed by seq_id: new record groups needed in failed prepare()

    // Single-range interleaved VMM KV pool (LLAMA_KV_VMM_POOL=1)
    struct vmm_kv_slab {
        ggml_backend_dev_t    dev           = nullptr;
        ggml_backend_buffer_t buf           = nullptr;
        ggml_backend_t        be            = nullptr;
        ggml_tensor         * slab_tensor   = nullptr;
        size_t                cell_stride   = 0;
        size_t                stream_stride = 0;
        uint32_t              kv_rows       = 0;
        std::vector<uint32_t> mapped_cells; // per stream: currently mapped cells [0, mapped_cells[s])
    };
    std::vector<vmm_kv_slab> vmm_slabs;
    std::map<ggml_backend_buffer_type_t, size_t> vmm_pool_no_alloc_pad;

    const vmm_kv_slab * vmm_pool_find_slab(const ggml_tensor * t) const;
    uint32_t resolve_pending_copy_src(uint32_t strm) const;
    void prune_dead_sc_info();

    // Lazy per-stream SJ-KVaRN staging VMM buffers (LLAMA_SLOT_STATE_LAZY=1)
    struct sj_lazy_vmm_buf {
        ggml_backend_dev_t         dev = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        ggml_backend_t             be  = nullptr;
        std::vector<ggml_tensor *> tensors; // non-view K/V staging tensors [ne0, kv_rows, n_stream]
        std::vector<uint8_t>       mapped_streams;
    };
    std::vector<sj_lazy_vmm_buf> sj_lazy_bufs;

    bool vmm_pool_sync(const slot_info * active_sinfo, bool allow_unmap);
    bool vmm_pool_ensure_stream_cells(uint32_t strm, uint32_t n_cells);
    bool sj_lazy_sync(const slot_info * active_sinfo, bool allow_unmap);
    bool sj_lazy_ensure_stream(uint32_t strm);
public:
    bool vmm_preflight_sinfo(const slot_info & sinfo);
private:

    // SJKV128: this cache's own hparams when it stores 128-wide K/V heads as 256-wide head pairs (null otherwise);
    // declared before hparams, which refers to it
    std::unique_ptr<llama_hparams> hparams_pair128;

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        // SJ-KVaRN: sealed record pool, I8 [rec_bytes*n_head_kv*sj_kvarn_n_groups]
        ggml_tensor * body = nullptr;
        // SJ-KVaRN tier of this layer: 0 = interior (sj_kvarn.bits_k/v, body_type), 1 = edge (sj_kvarn.edge_*); record geometry follows
        int       sj_kvarn_tier      = 0;
        uint32_t  sj_kvarn_bits_k    = 0;
        uint32_t  sj_kvarn_bits_v    = 0;
        ggml_type sj_kvarn_body_type = GGML_TYPE_F32;
        size_t    sj_kvarn_rec_bytes = 0;
        uint32_t  sj_kvarn_hkv_local = 0; // LLAMA_TSPLIT_SJKV_HEADS: per-layer local KV heads (0 = replicated)
        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
        bool      shared             = false; // tensors belong to the source cache (shared-cell draft cache): never forget them
    };

    bool v_trans = true;  // the value tensor is transposed

    using cow_alias_fn = bool (*)(ggml_backend_buffer_t, size_t, size_t, size_t);
    using cow_detach_fn = bool (*)(ggml_backend_buffer_t, size_t, size_t);
    using cow_page_fn = size_t (*)(ggml_backend_buffer_t);
    cow_alias_fn cow_alias = nullptr;
    cow_detach_fn cow_detach = nullptr;
    cow_page_fn cow_page = nullptr;
    bool cow_forked = false;
    void cow_detach_rows(const int64_t * rows, uint32_t count, uint32_t rows_per_stream) const;

    // LLAMA_KQ_MASK_DEVICE defers the f16 mask fill to the scheduler's input copy. With any KV layer in a host buffer the
    // attention can read the host mask with no copy, so the fill would never run (stale mask, NaN on CPU / -ngl 0).
    bool kq_mask_defer_ok = true;

    // NEONKERN: LLAMA_NK_KV_PAD decode padding step helper (returns 256 when unset or ineligible)
    uint32_t nk_kv_pad_for(uint32_t used_max_p1, uint32_t n_tps) const;
    // the indexer cache of qwen4exp (llama_memory_hybrid_idx) must pad n_kv exactly as its attention cache does, so it
    // takes the pad decision (stream count, SJ-KVaRN state) from that cache
    const llama_kv_cache * pad_peer = nullptr;
    uint32_t nk_kv_pad_step() const;
    mutable uint32_t nk_kv_pad_last_n_kv = 0;
    mutable int      nk_kv_pad_trace_n   = 0;

    // SJ-KVaRN state (see is_sj_kvarn()). Positions: [0, sink) exact rows 0..sink-1; [sink, B) sealed records
    // (sink..B in groups of `group`); [B, N) exact ring rows sink + (p - sink) % cap. Cells stay one per
    // position (cell index == position) so the mask and the sequence bookkeeping are unchanged.
    llama_sj_kvarn_config sj_kvarn;
    uint32_t sj_kvarn_cap           = 0; // ring rows
    uint32_t sj_kvarn_grid          = 0; // [#197] restore grid (n_ubatch): checkpoint floor, replay, state ring rows; 0 = off
    uint32_t sj_kvarn_split_grid    = 0; // [#197] full grid mode: seal schedule on grid cells + ubatch split at grid lines
    uint32_t sj_kvarn_n_groups      = 0; // records per head in the pool
    uint32_t sj_kvarn_n_groups_seal = 0; // static per-ubatch seal launch size
    bool     sj_kvarn_fused_rot_on  = false; // #139, see sj_kvarn_fused_rot()
    bool     sj_kvarn_kunrot_on     = false; // INKKV candidate A, see sj_kvarn_kunrot()
    int32_t  sj_kvarn_seal_iters    = 4;     // resolved once per cache from LLAMA_SJ_KVARN_SEAL_ITERS (default 4)
    // LLAMA_TSPLIT_SJKV_HEADS (-sm tensor): KV heads per device when the attention layers and their ring/body are split by
    // heads (0 = not split); the descriptor then carries this count, records are (group, local head) on each device.
    // sj_kvarn_mixed_split is true when some layers are head-split and others stay replicated (e.g. an unsplittable tile
    // weight on one layer), so replicated layers use a full-hkv descriptor.
    uint32_t sj_kvarn_hkv_local     = 0;
    bool     sj_kvarn_mixed_split   = false;
    uint32_t sj_kvarn_desc_hkv() const;
    size_t   sj_kvarn_sink_io_bytes(uint32_t n_sink, const ggml_tensor * t, uint32_t hkv_local) const; // F16 sink state bytes (whole rows when head-split)
    void sj_wush_upload(); // (re)upload sj_wush_host into the transform tensors
    std::map<int32_t, sj_wush_layer> sj_wush;  // EXPERIMENTAL WUSH-KV, see get_sj_wush()
    std::map<int32_t, std::vector<float>> sj_wush_host; // file contents per layer (AQ|AK|AV|AO), uploaded after the buffer clear
    uint64_t sj_wush_hash = 0;                 // FNV-1a 64 of the transform file (0 = off)
    size_t   sj_kvarn_rec_bytes[2]  = {0, 0}; // per tier (0 interior, 1 edge)
    uint32_t sj_kvarn_n_layers_edge = 0;      // cache layers on tier 1 (first + last edge_layers)
    bool sj_kvarn_swa = false; // bounded, unsealed staging slots with the ordinary SWA mask
    bool window_view_ok = false; // the graphs of this cache read K, V and the mask from the first cell on
    mutable bool sj_swa_plain_logged[2] = {false, false}; // SJSWAPLAIN, see sj_swa_plain_first_use()
    bool sj_kvarn_empty_restore_clear = false; // see set_sj_kvarn_empty_restore_clear

    // [NOSEAL] investigation switch LLAMA_SJKVARN_NOSEAL=<model layers>: those layers never seal (tier 1 with the
    // interior codec; their descriptor keeps the sealed end at the sink, so every position past the sink is read from the
    // ring), and the ring is sized to the whole context so no ring row is ever overwritten. Off (unset) by default.
    std::vector<int32_t> sj_kvarn_noseal_il;
    bool sj_kvarn_noseal = false;              // the switch is set (ring sized to the context), possibly with no layer
    static uint64_t sj_kvarn_new_life();
    static uint64_t lsa_new_id(); // also unlike the ids of other runs: a checkpoint can come from a file
    // the ring rows of cells [a, b) from or into buf, which holds [from, to): per layer the K rows, then the V rows
    void sj_rows_copy(uint32_t strm, uint32_t from, uint32_t to, uint32_t a, uint32_t b, uint8_t * buf, bool put) const;
    // per-stream bookkeeping (one stream per sequence; a single-sequence cache has exactly one)
    struct sj_kvarn_stream {
        uint32_t B         = 0;     // sealed end
        uint32_t B_pending = 0;     // proposed end, published after all layers complete
        bool     draining  = false; // an adaptive-tail flush is being sealed in flush_chunk steps
        uint32_t B_prev    = 0;     // sealed end before the current ubatch
        uint32_t N         = 0;     // positions present
        // positions [ring_lo, N) still hold their ring rows (lower ones were overwritten by p + cap or never
        // restored); a body truncation may reopen sealed groups there
        uint32_t ring_lo   = 0;
        // [SJLAZY] end of the highest cell whose ring row was written, and a number no other life of a stream has: rows that
        // a checkpoint left in the ring are the saved ones while the number is the same and no cell a ring length on was written
        uint32_t row_hi    = 0;
        uint64_t life      = sj_kvarn_new_life();
        // [SJLAZY] sj_rows_put() wrote the rows [put_lo, put_hi) of a checkpoint of life put_life, to be loaded next
        uint64_t put_life  = 0;
        uint32_t put_lo    = 0, put_hi = 0;
        // LLAMA_LSA_CKPT_KEEP: the exact checkpoints (their cell count n) below which no cell was removed since they were made,
        // so the LSA index still holds their cells
        struct lsa_ckpt { uint64_t lsa_id; uint32_t n; };
        mutable std::vector<lsa_ckpt> lsa_ckpts;
        mutable uint64_t lsa_id = lsa_new_id(); // another number after every removal of cells that ended one of them
        // [#240] an exact checkpoint restored the stream at this position: the next prefill_cut there keeps it as is
        int64_t  exact_at  = -1;
        // paged pool only: logical group g of this stream lives in pool record table[g] (-1: not allocated).
        // Groups [0, (B - sink)/group) are allocated, the rest are not.
        std::vector<int32_t> table;
    };
    std::vector<sj_kvarn_stream> sj_kvarn_st;
    sj_kvarn_stream b1_sj_pre; // [B1] the bookkeeping before the current layer-major call (for b1_sj_rewind)
    // Paged record pool (n_stream > 1): records are handed out per group at seal time from a free list and
    // reference counted (seq_cp shares sealed records, which are immutable). Phase 1 (per-stream contexts) sizes
    // the pool for every stream at full length, so it never runs out; with --kv-unified the pool holds
    // n_groups_seq records in total, shared by all streams, and prepare() refuses a ubatch that would need more.
    bool     sj_kvarn_paged        = false;
    bool     sj_kvarn_shared_pool  = false; // --kv-unified: one budget shared by all streams
    uint32_t reserve_cap           = 0;     // set_reserve_cap()
    uint32_t sj_kvarn_n_groups_seq = 0;     // logical groups one stream can address
    uint32_t sj_kvarn_kv_rows      = 0;     // rows per stream of the K/V tensors (sink + ring + f16 sink rows)
    std::vector<int32_t>  sj_kvarn_free;    // free pool records (stack)
    std::vector<uint16_t> sj_kvarn_ref;     // per pool record reference count
    struct {
        void (*cancel)(void *) = nullptr;
        void * user = nullptr;
        std::vector<uint32_t> limits;
        std::vector<int32_t> records;
        uint32_t first_group = UINT32_MAX;
        uint32_t guard_tokens = 0;
        size_t min_free_bytes = 0;
        size_t record_bytes = 0;
        ggml_backend_buffer_type_t buft = nullptr;
    } scratch;
    void     sj_kvarn_free_put(int32_t r); // a record back on the free list (sorted, lowest on top, with elastic KV)
    uint32_t elastic_floor_groups = 0;     // fork (WIN0LOAN): shared pool: never fewer groups mapped than this
    void     sj_kvarn_reset_stream(uint32_t strm);              // drop all records and state of one stream
    void     sj_kvarn_release_groups(uint32_t strm, uint32_t g0); // drop the stream's records of groups >= g0
    bool     sj_kvarn_alloc_groups(uint32_t strm, uint32_t g0, uint32_t g1); // allocate records for groups [g0, g1)
    uint64_t sj_kvarn_maintenance_count = 0;
    uint64_t sj_kvarn_maintenance_groups = 0;

    uint32_t sj_kvarn_ring_row(uint32_t pos) const { return pos < sj_kvarn.sink ? pos : sj_kvarn.sink + (pos - sj_kvarn.sink) % sj_kvarn_cap; }

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    uint32_t n_swa = 0; // fork (WIN0LOAN): moves at runtime when dwin_on() (llama-kv-dwin.cpp), else fixed

    // positions [0, n_swa_sink) are never SWA-masked or evicted (attention sinks)
    // used by the optional MTP drafter attention window (--spec-draft-window); 0 = off
    uint32_t n_swa_sink = 0;
    const bool is_indexer = false;
    const uint32_t idx_ring_rows = 0;
    std::vector<std::vector<uint32_t>> idx_ring_cell;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // the K rotation is the functional Hadamard transform of a DSA lightning-indexer cache (not tuning): the indexer
    // graphs of deepseek32/dots3note multiply by it as one full-width matrix, so it must span the whole head
    bool attn_rot_k_full = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    struct sj_kvarn_maintenance_graph {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        ggml_backend_t backend = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_tensor * desc[2] = {nullptr, nullptr};      // per tier (head-split hkv when split, else full hkv)
        ggml_tensor * desc_full[2] = {nullptr, nullptr}; // per tier, full hkv for replicated layers in a mixed-split cache
    };
    std::vector<std::vector<sj_kvarn_maintenance_graph>> sj_kvarn_maintenance_graphs; // [stream][backend]
    // [B1] per ubatch of the current layer-major call: the stream bookkeeping its graph sees (B_old = sealed end
    // before it, B = after its seal)
    struct b1_sj_view { uint32_t B_old, B, N, ring_lo; bool draining; };
    std::vector<b1_sj_view> b1_sj;
    size_t   b1_sj_cur  = 0;
    uint32_t b1_sj_strm = 0;     // the call's stream
    bool     b1_sj_bad  = false; // a save failed (paged pool exhausted): every seek fails, the call falls back
    std::vector<uint32_t> b1_sj_new; // paged: groups whose records this call took (for b1_sj_rewind)
    std::vector<std::vector<sj_kvarn_maintenance_graph>> b1_sj_graphs; // [stream][cache layer]: one seal node each
    bool maintain_sj_kvarn_stream(llama_context * lctx, uint32_t strm);

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    // fork: stream_buft/stream_dev (block KV streaming) put the matrices of host-backed streamed layers on the device
    void init_rotation(const char * name_tag, ggml_backend_buffer_type_t stream_buft = nullptr, ggml_backend_dev_t stream_dev = nullptr);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    struct kv_stream_runtime_owner {
        using feedback_fn_t = bool (*)(
            void *, uint64_t *, uint64_t *, double *, uint32_t *,
            uint32_t *, uint32_t *, uint32_t *);
        using span_feedback_fn_t = bool (*)(void *, double);
        using reconfigure_fn_t = bool (*)(void *, uint32_t, uint32_t);
        using repartition_fn_t = bool (*)(void *, uint32_t);
        using decode_layout_fn_t = bool (*)(void *, uint32_t);
        using mark_dirty_rows_fn_t = bool (*)(void *, const int64_t *, size_t);
        using resize_pool_fn_t = bool (*)(void *, size_t, uint32_t, uint32_t);

        void * runtime = nullptr;
        void (*free_fn)(void *) = nullptr;
        feedback_fn_t feedback_fn = nullptr;
        span_feedback_fn_t span_feedback_fn = nullptr;
        reconfigure_fn_t reconfigure_fn = nullptr;
        repartition_fn_t repartition_fn = nullptr;
        decode_layout_fn_t decode_layout_fn = nullptr;
        mark_dirty_rows_fn_t mark_dirty_rows_fn = nullptr;
        resize_pool_fn_t resize_pool_fn = nullptr;
        uint32_t layer_count = 0;
        uint32_t minimum_ring_slots = 0;
        uint32_t decode_layout_pages = 0;
        uint32_t starved_evaluations = 0;
        uint32_t overprovisioned_evaluations = 0;
        uint32_t evaluations_since_repartition = UINT32_MAX;
        uint64_t previous_deadline_samples = 0;
        uint64_t previous_deadline_misses = 0;
        int64_t previous_adapt_us = 0;
        uint32_t previous_query_tokens = UINT32_MAX;

        ~kv_stream_runtime_owner() {
            if (runtime != nullptr) {
                free_fn(runtime);
            }
        }
    };

    // Declared before ctxs_bufs so the custom buffers release their runtime
    // references before this owner releases the initial reference.
    kv_stream_runtime_owner kv_stream_runtime;
    llama_memory_bufs ctxs_bufs;

    // Planned per-card shared stage bytes for no_alloc dry-run memory_breakdown() (avoids reading process-global stage state).
    std::map<std::pair<const ggml_context *, ggml_backend_buffer_type_t>, size_t> dryrun_stage_bytes;

    // LLAMA_LSA_RESIDENT=auto kept every body on the card: no resident-only behavior (tile skip flag stays as with residency off)
    bool lsa_res_auto_off = false;
    // true iff at least one KV layer actually allocated an LSA resident strip/page buffer (false when RESIDENT is off,
    // RESIDENT=auto kept bodies on card, or the backend has no strip/page buffer type such as -sm tensor meta backend)
    bool lsa_has_resident = false;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TREE1SEQ state per sequence (see tree1seq_arm)
    struct tree1seq_state {
        bool armed         = false; // set by tree1seq_arm, consumed by the ubatch that holds the tree
        bool recorded      = false; // the columns' cells are known (until tree1seq_commit or the next arm)
        bool live          = false; // planned in the decode now running: the ubatches holding columns get the ancestor bits
        bool planned       = false; // tree1seq_plan placed the columns (col_*)
        bool batch_checked = false; // tree1seq_check_batch validated this batch's tree layout
        const char * declined = nullptr; // why the tree fell back to its chain (columns 0..n_chain-1)
        int32_t n_chain = 1;
        std::vector<int32_t>  parent;
        std::vector<int32_t>  depth;
        std::vector<uint64_t> anc;
        std::vector<int32_t>  col_ub;          // ubatch row of each column
        std::vector<const llama_pos *> col_ubpos; // the ubatch of each column (its pos array)
        std::vector<uint32_t> col_cell;        // cell of each column
        uint32_t              strm        = 0;  // stream owning seq (seq_to_stream[seq])
        uint32_t              cell0       = 0;  // cell of column 0; column c is cell cell0 + c (SJ-KVaRN)
        llama_pos             pos0        = -1; // position of column 0
        llama_pos             batch_pos0  = -1; // column 0 position validated in tree1seq_check_batch
        uint32_t              batch_n_pre = 0;  // non-tree rows of seq before the tree in this batch
        uint32_t              prep_cell0  = 0;  // expected cell of column 0 during prepare()
        // SJ-KVaRN pre-apply snapshot so commit matches chain-verify seal bookkeeping
        bool                  sj_pre_valid    = false;
        uint32_t              sj_pre_B        = 0;
        bool                  sj_pre_draining = false;
        uint32_t              sj_ub_pos0      = 0;
        uint32_t              sj_n_pre        = 0;
    };
    std::map<llama_seq_id, tree1seq_state> tree1;
    // CUDA backends with queued on-stream tree compaction (synced before host state reads/writes or buffer clears)
    mutable std::vector<ggml_backend_t> tree1_async_backends;
    void tree1seq_async_sync() const;
    void tree1seq_compact_rows(llama_context * lctx, uint32_t strm, const std::vector<uint32_t> & src_rows, const std::vector<uint32_t> & dst_rows, bool move_f16_sink);
    bool first_fit = false;
    bool swa_dryrun_keep = false;
    bool swa_full        = false;

    // [INKB1] b1_undo_mark / b1_undo
    struct {
        bool on    = false;
        bool whole = false;
        std::vector<uint32_t> heads;
        llama_kv_cells_vec    cells;
        std::vector<std::pair<uint32_t, uint32_t>> filled; // (stream, cell)
        std::vector<std::vector<uint32_t>> idx_ring_cell;
    } b1_undo_st;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    // single-card drafter mirroring shared target KV layers off a Meta (-sm tensor) parent cache
    struct shared_kv_mirror {
        ggml_tensor * src_k = nullptr;
        ggml_tensor * src_v = nullptr;
        ggml_tensor * dst_k = nullptr;
        ggml_tensor * dst_v = nullptr;
        uint32_t      il_share = 0;
    };
    std::vector<shared_kv_mirror>              shared_kv_mirrors;
    size_t                                     shared_kv_mirror_bytes = 0;
    std::vector<uint8_t>                       shared_mirror_tmp;
    int                                        shared_mirror_refs = 0;   // target: active mirroring drafter caches
    struct shared_mirror_sub {
        bool                                       active    = false;
        bool                                       dirty_all = true;
        std::vector<std::pair<uint32_t, uint32_t>> rows; // (stream, cell)
    };
    std::vector<shared_mirror_sub>             shared_mirror_subs;       // target: one dirty list per drafter cache
    int                                        shared_mirror_slot = -1;  // drafter: its index in other->shared_mirror_subs
    bool                                       in_prepare = false;
    bool                                       swa_low    = false; // prepare(): the batch is small, a window cache places it low (llama_kv_swa_low_margin)
    bool                                       swa_reverse = false; // prepare(): a larger batch of a window cache takes the lowest free cells from its last token on
    bool                                       shared_meta_unmirrored = false; // a shared layer still reads Meta KV

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // TurboQuant rotation matrices (128x128, row-major stored)
    ggml_tensor * turbo_rotation = nullptr;      // R (forward rotation)
    ggml_tensor * turbo_rotation_inv = nullptr;   // R^T = R^{-1} (inverse rotation)

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization (128 floats)
    ggml_tensor * turbo_innerq_scale_inv = nullptr;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;
    static void state_write_stream_loop(
            llama_io_write_i & io,
            uint32_t n_stream,
            const llama_kv_cells_vec & v_cells,
            const std::vector<uint32_t> & v_heads,
            uint32_t n_swa,
            llama_swa_type swa_type,
            uint32_t n_swa_sink,
            bool keep_layout,
            llama_seq_id seq_id,
            const std::function<void(const cell_ranges_t &)> & write_meta_fn,
            const std::function<void(const cell_ranges_t &)> & write_data_fn,
            std::vector<std::vector<uint32_t>> * saved_cells_out,
            uint32_t back = 0,         // without the newest positions of seq_id
            bool drop_masked = false); // with keep_layout: without the cells the window masks

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    // dropped, when set: a KEEP_LAYOUT save whose layout does not fit leaves out its masked SWA cells (marked here)
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr,
            const std::vector<uint32_t> * layout = nullptr, uint32_t layout_head = 0, std::vector<bool> * dropped = nullptr,
            bool mirrored = false); // mirrored: another cache takes this layout; drop masked cells only
    // dropped (empty = none): the saved cells state_read_meta did not place; their rows are read and discarded
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo,
            const std::vector<bool> & dropped = {});

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);

    // SJ-KVaRN truncation into the sealed body (see the comment above sj_kvarn_truncate_body in llama-kv-cache.cpp)
    uint32_t sj_kvarn_floor_g(uint32_t pos) const;
    // [#197] the sealed-end schedule: B after one more ubatch starting in the grid cell at G (or at pos0 without grid)
    uint32_t sj_kvarn_next_B(uint32_t B, uint32_t G) const;
    // seal schedule transition for one ubatch of nt tokens starting at cell pos0
    void     sj_kvarn_step_seal(uint32_t B_in, bool draining_in, uint32_t pos0, uint32_t nt, uint32_t & B_out, bool & draining_out) const;
    // [#197] the sealed end a split-free prefill of [0, end) leaves (grid schedule only)
    uint32_t sj_kvarn_replay_B(uint32_t end) const;
    uint32_t sj_kvarn_seq_stream(llama_seq_id seq_id) const;
    uint32_t sj_kvarn_reopen_lo(uint32_t s) const;
    bool     sj_kvarn_truncate_target(uint32_t s, uint32_t p0, uint32_t & B_new) const;
    bool     sj_kvarn_rm_plan(llama_seq_id seq_id, llama_pos p0, llama_pos p1,
                              std::vector<uint32_t> * s_reset, std::vector<uint32_t> * s_trunc) const;
    bool     sj_kvarn_truncate_body(uint32_t s, uint32_t p0);
    // SJ-KVaRN addresses cells, not positions (M-RoPE image tokens share a position): map the callers' positions to cells
    uint32_t  sj_kvarn_cell_of(uint32_t s, llama_pos p) const; // first cell with a position >= p
    llama_pos sj_kvarn_pos_of(uint32_t s, uint32_t c) const;
    uint32_t  sj_kvarn_rm_floor_cell(uint32_t s, uint32_t c) const;

    std::vector<int64_t> sj_kvarn_swa_state_config() const;

    // SJ-KVaRN sequence state (format: see the comment above state_write_sj_kvarn in llama-kv-cache.cpp)
    void state_write_sj_kvarn(llama_io_write_i & io, llama_seq_id seq_id) const;
    uint32_t state_read_sj_kvarn (llama_io_read_i  & io, llama_seq_id seq_id); // returns the cells restored
public:
    // [#240] exact checkpoint section (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT): seal state + open ring rows of one sequence
    void state_write_sj_ckpt(llama_io_write_i & io, llama_seq_id seq_id, bool lazy = false, uint32_t back = 0) const; // back: without the newest cells
    uint32_t swa_back_max(llama_seq_id seq_id) const; // [CKPTBACK] how many tokens ago a window may end whose cells are all still here; seq_id < 0: at most
    void state_read_sj_ckpt (llama_io_read_i  & io, llama_seq_id seq_id);
private:

    // prepare(): by sequence, the first of several output rows; those behind it may be drafts and go again. -1: none
    std::vector<llama_pos> swa_certain;
    uint32_t               swa_no_room = 0;
};

// fork UBDEFAULT: while one is alive on this thread, init_full() of `kv` sizes its graph over `cells` cells instead of
// the whole cache (a prompt reserve sized against used cells; the caller re-reserves before the cache outgrows it).
struct llama_kv_reserve_bound {
    llama_kv_reserve_bound(const llama_kv_cache * kv, uint32_t cells);
    ~llama_kv_reserve_bound();
    const llama_kv_cache * prev_kv;
    uint32_t prev_cells;
};

// The ubatches of a batch in which some sequences have drafts and others prompts, over a window cache with one stream (llama_kv_cache::prepare).
// A full pool has the cells of the windows and of one ubatch: a smaller ubatch leaves some for the drafts; if none does, the drafts count.
struct llama_kv_draft_split {
    uint32_t n_ub = 0; // what fitted when a batch had to be cut (0: none had to), tried first for the next 64 batches with drafts
    uint32_t used = 0;

    // split(n_ubatch, mode, no_room): the context of the batch, or nullptr with no_room = drafts_no_room() if the window cache has no cells for it
    template <typename F>
    llama_memory_context_ptr run(const llama_batch & batch, const uint32_t n_ubatch, const F & split) {
        uint32_t   no_room = 0;
        const bool cut     = n_ub > 0 && n_ub < n_ubatch && has_drafts(batch);
        llama_memory_context_ptr res;
        if (cut && used++ < 64) {
            res = split(n_ub, llama_kv_cache::drafts::hold, no_room);
        }
        if (!res) {
            no_room = 0;
            res     = split(n_ubatch, llama_kv_cache::drafts::hold, no_room);
            if (cut) {
                n_ub = used = 0;
            }
        }
        // (so many rows that an ubatch is full of them are no drafts)
        const uint32_t n_rows = no_room, n_less = GGML_PAD(n_rows, 32);
        for (const uint32_t n : { n_less < n_ubatch/2 ? n_ubatch - n_less : 0, n_rows < n_ubatch ? n_ubatch/2 : 0 }) {
            if (!res && n_rows > 0 && n > 0) {
                res  = split(n, llama_kv_cache::drafts::hold, no_room);
                n_ub = res ? n : 0;
                log(n_rows, n, n_ubatch, res != nullptr);
            }
        }
        if (!res && n_rows > 0) {
            res = split(n_ubatch, llama_kv_cache::drafts::hold_if_room, no_room);
        }
        return res;
    }

private:
    static bool has_drafts(const llama_batch & batch);
    static void log(uint32_t n_rows, uint32_t n_ub, uint32_t n_ubatch, bool fits);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv, bool single_seq = false);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    bool update_needs_reserve() const override { return do_shift || !ubatches.empty(); }

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    bool has_kv_stream_targets() const override;
    std::vector<llama_kv_stream_active_target> get_kv_stream_active_targets() const override;

    // [B1] layer-major prefill: the per-ubatch view is i_cur + n_kv (the slot infos are kept anyway)
    bool b1_supported() const override;
    bool b1_ready() const; // b1_supported() without the check for a sliding window
    void b1_save() override;
    bool b1_seek(size_t i) override;
    bool tree1seq_live(const llama_ubatch * ubatch) const override;
    const void * get_lsa_ctx_key() const override { return kv; }
    const llama_kv_cache * get_kv() const { return kv; }
    // [INKB1] the same, plus the cell metadata and n_kv_rows of each ubatch (llama_kv_cache::b1_cells_*): for a cache
    // whose later ubatches reuse the cells of earlier ones (the SWA half of an iSWA memory)
    bool b1_cells_supported() const { return kv->b1_cells_supported(); }
    void b1_save_cells();
    bool b1_seek_cells(size_t i);
    // before the call's first apply / when none of its graphs has started (llama_kv_cache::b1_undo_*)
    bool b1_undo_mark(bool whole) { return kv->b1_undo_mark(sinfos, whole); }
    void b1_undo() { kv->b1_undo(); }

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_kv_first() const; // the cell its views and masks start at, see llama_kv_cache::window_view
    uint32_t get_n_stream_cache() const; // streams of the cache (1 = unified: one-stream masks)
    uint32_t get_n_kv_rows() const;
    uint32_t get_kv_size() const; // cells of the cache (LSA index cache rows on SJ-KVaRN)
    // fork (Q4ARCH-G4): expose SWA window size to graph builders (QSA pool/mask selection)
    uint32_t get_n_swa() const;
    // fork PPLAN: the n_kv the rest of this batch reaches plus `extra` cells (0 for a reserve / update context), and a
    // temporary n_kv for a graph that only sizes the compute buffers (llama_context::prompt_plan); returns the old one
    uint32_t n_kv_ahead(uint32_t extra) const;
    uint32_t set_n_kv_plan(uint32_t v);

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_k_storage(int32_t il) const { return kv->get_k_storage(il); }

    // TurboQuant rotation accessors
    ggml_tensor * get_turbo_rotation() const;
    ggml_tensor * get_turbo_rotation_inv() const;

    // Override virtual methods from llama_memory_context_i
    ggml_tensor * get_turbo_rot_forward() const override;
    ggml_tensor * get_turbo_rot_inverse() const override;

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization
    ggml_tensor * get_turbo_innerq_scale_inv() const override;

    // SJ-KVaRN (see llama_kv_cache)
    bool is_sj_kvarn() const;
    ggml_tensor * get_sj_kvarn_body(int32_t il) const;
    const llama_sj_kvarn_config & get_sj_kvarn() const;
    bool kv_tier_on() const;
    bool sj_kvarn_fused_rot() const; // #139: the cache write rotates K/V (graph skips its K/V WHT)
    bool is_sj_kvarn_swa() const;    // SJSWAPLAIN (see llama_kv_cache)
    llama_swa_type get_swa_type() const;
    bool sj_swa_plain_first_use(int which) const;
    bool sj_kvarn_kunrot() const;    // INKKV candidate A: K un-rotated in the cache
    bool sj_kvarn_pair128() const;   // SJKV128: 128-wide heads stored as 256-wide head pairs
    int  sj_kvarn_rot_group() const; // ggml_turbo_wht group of the cache basis (256; 128 for pairs and turbo4 bodies)
    const llama_kv_cache::sj_wush_layer * get_sj_wush(int32_t il) const; // EXPERIMENTAL WUSH-KV
    ggml_tensor * build_input_sj_kvarn_desc(ggml_context * ctx, const llama_ubatch & ubatch) const;
    void set_input_sj_kvarn_desc(ggml_tensor * dst, const llama_ubatch * ubatch, int tier = 0, bool force_full_hkv = false) const;
    // SJMTP: the source SJ-KVaRN cache of a shared-cell drafter cache (null otherwise), and its descriptor for this ubatch
    const llama_kv_cache * get_sj_src() const;
    void set_input_sj_src_desc(ggml_tensor * dst, const llama_ubatch * ubatch, int tier) const;
    // multi-stream caches: padded attended position count of each stream of the current ubatch (empty otherwise)
    std::vector<uint32_t> get_sj_kvarn_n_kv_streams() const;
    // active physical stream IDs of the current ubatch (empty on reserve/single-stream caches; caller treats empty as {0})
    std::vector<uint32_t> get_active_streams() const;
    int get_sj_kvarn_layer_tier(int32_t il, uint32_t & bits_k, uint32_t & bits_v) const;
    bool has_sj_kvarn_edge_tier() const;
    bool has_sj_kvarn_mixed_split() const;
    bool is_sj_kvarn_layer_split(int32_t il) const;
    bool has_lsa_resident() const;
    bool kv_tier_enabled() const;
    bool kv_tier_stage3_hybrid() const;
    int64_t kv_tier_resident_cells() const;
    ggml_tensor * build_sj_kvarn_seal(ggml_context * ctx, ggml_tensor * k_store, ggml_tensor * v_store, ggml_tensor * desc, int32_t il) const;
    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    uint32_t get_n_stream_cur() const;
    bool can_use_causal_mrange(const llama_ubatch * ubatch, bool causal_attn, bool is_reserve) const;
    bool set_input_causal_mrange(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    // fork compat: dense mask without kv_rows
    void set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_lsa_pos   (ggml_tensor * cell_pos, ggml_tensor * q_pos, const llama_ubatch * ubatch) const; // LSA probe
    int64_t set_input_sj_far_mask(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    bool has_layer(int32_t il) const;
    llama_pos get_seq_pos_min(llama_seq_id seq_id) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;
    // strictly-past mask for read-only LoopCD coda pass (masks out current ubatch cells: pos >= seq_pos_min)
    void set_input_past_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_inklsa(const struct llama_inklsa_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const;
    int64_t set_input_inklsa_sj(const struct llama_inklsa_inputs & in, const llama_kv_cache_context * mswa, const llama_ubatch * ubatch, uint32_t extent) const;
    void set_input_inkrel(const struct llama_inkrel_inputs & in, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

public:
    // TREELITE-b: the cell that row i of the current ubatch was given in this cache (one stream), -1 if unknown
    int64_t get_cell_idx(uint32_t i) const {
        if (i_cur >= sinfos.size() || sinfos[i_cur].idxs.size() != 1 || i >= sinfos[i_cur].idxs[0].size()) {
            return -1;
        }
        return (int64_t) sinfos[i_cur].idxs[0][i];
    }

private:

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
    // [SWA_VIEW] the first of them, and the n_kv it belongs to (a planned n_kv starts at 0)
    uint32_t kv_first      = 0;
    int32_t  kv_first_n_kv = 0;

    // [B1] n_kv of each ubatch, recorded right after its apply()
    std::vector<int32_t> b1_n_kv;
    std::vector<uint32_t> b1_kv_first;
    // [INKB1] b1_save_cells: the cells after each ubatch's apply; the entry of the ubatch the cache holds is vacant
    std::vector<llama_kv_cells_vec> b1_cells;
    std::vector<uint32_t> b1_n_kv_rows;
    size_t b1_cells_live = 0;
    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};

// TREE1SEQ: the next ubatch of seq carries an armed tree (its positions repeat and fall back by design)
bool llama_tree1seq_armed(const llama_memory_i * mem, llama_seq_id seq);
// TREE1SEQ: drop the arms whose batch breaks the tree layout (see llama_kv_cache::tree1seq_check_batch)
void llama_tree1seq_check_batch(const llama_memory_i * mem, const llama_batch & batch);

// [PFDIAG] host-time hooks of llama-kv-cache.cpp, called by the hybrid_idx wrapper (LLAMA_DECODE_HOST_US=1)
void llama_pfdiag_kv_begin(uint32_t n);
void llama_pfdiag_kv_mark(int which);
void llama_pfdiag_kv_report(const char * tag, size_t n_ub);
